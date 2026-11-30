using System.Globalization;
using Amql.Inference;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil sharpen: the pure parts ────────────────────────────────────────────
//
// SharpenProbe   the synthetic retrieval task: filler text laid out to a length, K
//                planted "the code for <word> is <number>" facts at even depths, a
//                question for each. Deterministic from a seed, no model data.
// SharpenLevers  which weight sets each softmax attention layer's sharpness, and
//                the patch delta that multiplies its attention logits by s.
// SharpenSearch  the bounded coordinate search over layer groups and then single
//                layers, behind ISharpenScorer, with a short-length guard and a
//                drift guard, and a budget in forward passes.

/// <summary>One planted fact: its key, its value, where its text starts in the context, and
/// its depth (0 at the start of the filler, 1 at its end).</summary>
public sealed record SharpenFact(string Key, string Value, int At, double Depth);

/// <summary>A probe context: the tokens to read and the facts planted in them.</summary>
public sealed record SharpenProbeLayout(int[] Context, IReadOnlyList<SharpenFact> Facts);

/// <summary>One question's teacher-forced reading: the summed log p of the right value's tokens,
/// and whether every one of them was the model's first choice.</summary>
public sealed record SharpenAnswer(double LogProb, bool Top1);

/// <summary>A probe's score: the mean over questions of the right value's log p (nats, 0 is
/// certain) and the share of questions whose value was the first choice throughout.</summary>
public sealed record SharpenProbeScore(double MeanLogProb, double Top1Share, int Questions)
{
    public static SharpenProbeScore From(IReadOnlyList<SharpenAnswer> answers) => answers.Count == 0
        ? new(0, 0, 0)
        : new(answers.Average(a => a.LogProb), (double)answers.Count(a => a.Top1) / answers.Count, answers.Count);
}

/// <summary>The synthetic retrieval probe (pure: tokenisation comes in as a function).</summary>
public static class SharpenProbe
{
    /// <summary>Filler is laid down in blocks of this many tokens, in a shuffled order.</summary>
    public const int Block = 256;

    public static string FactText(string key, string value) => $"\n\nThe code for {key} is {value}.\n\n";

    public static string Question(string key) => $"What is the code for {key}? Reply with the number only.";

    /// <summary>The words that complete "The code for {key} is" in a plain (template-less) probe.</summary>
    public static string PlainQuestion(string key) => $"\n\nThe code for {key} is";

    /// <summary><paramref name="count"/> distinct made-up words of three syllables (so none is a
    /// prefix of another), from the random source.</summary>
    public static List<string> Keys(Random random, int count)
    {
        const string consonants = "bdfgklmnprstvz", vowels = "aeiou";
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var keys = new List<string>(count);
        for (int guard = 0; keys.Count < count; guard++)
        {
            if (guard > 1_000_000) throw new InvalidOperationException("could not make enough distinct keys");
            var chars = new char[6];
            for (int s = 0; s < 3; s++)
            {
                chars[2 * s] = consonants[random.Next(consonants.Length)];
                chars[2 * s + 1] = vowels[random.Next(vowels.Length)];
            }
            string word = new(chars);
            if (seen.Add(word)) keys.Add(word);
        }
        return keys;
    }

    /// <summary><paramref name="count"/> distinct five-digit numbers.</summary>
    public static List<string> Values(Random random, int count)
    {
        if (count > 90000) throw new ArgumentOutOfRangeException(nameof(count), "at most 90,000 distinct values");
        var seen = new HashSet<int>();
        var values = new List<string>(count);
        while (values.Count < count)
        {
            int v = random.Next(10000, 100000);
            if (seen.Add(v)) values.Add(v.ToString(CultureInfo.InvariantCulture));
        }
        return values;
    }

    /// <summary>
    /// A context of exactly <paramref name="length"/> tokens: <paramref name="head"/> (the prompt's
    /// opening), then filler from <paramref name="filler"/> in blocks of <see cref="Block"/> tokens
    /// in a seeded shuffled order (reshuffled each time the filler runs out), with
    /// <paramref name="facts"/> facts planted at depths (i + ½)/K of the filler.
    /// </summary>
    public static SharpenProbeLayout Build(IReadOnlyList<int> filler, IReadOnlyList<int> head, int length, int facts, int seed,
        Func<string, int[]> encode)
    {
        if (filler.Count == 0) throw new ArgumentException("the filler text is empty", nameof(filler));
        if (facts < 1) throw new ArgumentOutOfRangeException(nameof(facts), "at least one fact");
        var random = new Random(seed);
        var keys = Keys(random, facts);
        var values = Values(random, facts);
        var factIds = Enumerable.Range(0, facts).Select(i => encode(FactText(keys[i], values[i]))).ToList();
        long room = (long)length - head.Count - factIds.Sum(f => (long)f.Length);
        if (room < facts)
        {
            throw new ArgumentException($"{length} tokens cannot hold the prompt's opening ({head.Count}) and {facts} facts " +
                $"({factIds.Sum(f => f.Length)} tokens) with filler between them; give a longer length or fewer facts");
        }

        // Where each fact goes, in filler tokens laid before it.
        var cuts = Enumerable.Range(0, facts).Select(i => (long)Math.Round((i + 0.5) / facts * room)).ToArray();
        var context = new List<int>(length);
        context.AddRange(head);
        var planted = new List<SharpenFact>(facts);
        int blocks = (filler.Count + Block - 1) / Block;
        var order = new int[blocks];
        int pos = blocks, inBlock = 0;   // pos == blocks: shuffle before the next block
        long laid = 0;
        void Lay(long until)
        {
            while (laid < until)
            {
                if (pos >= blocks)
                {
                    for (int i = 0; i < blocks; i++) order[i] = i;
                    random.Shuffle(order);
                    pos = 0;
                    inBlock = 0;
                }
                int b = order[pos], size = BlockLength(b);
                int take = (int)Math.Min(until - laid, size - inBlock);
                for (int t = 0; t < take; t++) context.Add(filler[b * Block + inBlock + t]);
                inBlock += take;
                laid += take;
                if (inBlock == size)
                {
                    pos++;
                    inBlock = 0;
                }
            }
        }
        int BlockLength(int b) => Math.Min(Block, filler.Count - b * Block);
        for (int i = 0; i < facts; i++)
        {
            Lay(cuts[i]);
            planted.Add(new SharpenFact(keys[i], values[i], context.Count, (double)cuts[i] / room));
            context.AddRange(factIds[i]);
        }
        Lay(room);
        return new SharpenProbeLayout(context.ToArray(), planted);
    }
}

/// <summary>What a patch changes to sharpen a layer's attention.</summary>
public enum SharpenLeverKind
{
    /// <summary>The weighted query norm's gain: what it applies, w + offset, times s.</summary>
    QueryNormGain,

    /// <summary>The per-channel query scale of a conditioned layer.</summary>
    QueryChannelScale,

    /// <summary>The query rows of the q projection (and its bias), times s.</summary>
    QueryRows,

    /// <summary>The weighted key norm's gain, where the query has no lever (scores are bilinear in q and k).</summary>
    KeyNormGain,
}

/// <summary>One tensor whose change sharpens the attention of <see cref="Layers"/> (several when
/// layers share it). <see cref="Width"/> is its element count for a vector; for
/// <see cref="SharpenLeverKind.QueryRows"/> the matrix is [<see cref="Rows"/> × <see cref="Width"/>].</summary>
public sealed record SharpenLever(IReadOnlyList<int> Layers, SharpenLeverKind Kind, OperandRef Operand, float Offset, int Width,
    int Rows = 1, OperandRef? Bias = null, int HeadDim = 0, bool Gated = false)
{
    public bool IsVector => Kind != SharpenLeverKind.QueryRows;

    public string Name => Layers.Count == 1 ? $"L{Layers[0]}" : "L" + string.Join("+", Layers);

    public string Describe() => Kind switch
    {
        SharpenLeverKind.QueryNormGain => Offset == 0 ? "q norm gain" : $"q norm gain (applied as w{Offset:+0.###;-0.###})",
        SharpenLeverKind.QueryChannelScale => "query channel scale",
        SharpenLeverKind.QueryRows => Gated ? "q_proj query rows (gate rows left) and bias" : "q_proj rows and bias",
        SharpenLeverKind.KeyNormGain => Offset == 0 ? "k norm gain" : $"k norm gain (applied as w{Offset:+0.###;-0.###})",
        _ => Kind.ToString(),
    };
}

/// <summary>A layer no lever is chosen for, and why.</summary>
public sealed record SharpenSkip(int Layer, string Reason);

/// <summary>Which weight sets each layer's attention sharpness, and the deltas that scale it.</summary>
public static class SharpenLevers
{
    /// <summary>
    /// The lever of every softmax attention layer, read from the plan. In order of preference:
    /// the weighted query norm's gain (scaling q_proj would be cancelled by the norm); the query
    /// channel scale; the q projection's query rows (with no query norm, scores are linear in q, so
    /// s·q multiplies every logit by s, and RoPE, a rotation, commutes with it); the key norm's gain
    /// (scores are bilinear, so s·k does the same) where values are not taken from the keys.
    /// Layers that are not softmax attention, windowed layers shorter than <paramref name="length"/>
    /// (unless <paramref name="windowed"/>), and layers whose query and key are both renormalised
    /// without a gain or clipped to a length are skipped with the reason. Layers that share a tensor
    /// share one lever.
    /// </summary>
    public static (List<SharpenLever> Levers, List<SharpenSkip> Skipped) Choose(IReadOnlyList<LayerPlan> layers, long length, bool windowed)
    {
        var byOperand = new Dictionary<OperandRef, (SharpenLever Lever, List<int> Layers)>();
        var order = new List<OperandRef>();
        var skipped = new List<SharpenSkip>();
        for (int l = 0; l < layers.Count; l++)
        {
            var L = layers[l];
            if (L.Attention is not { } a)
            {
                string what = L.LinearAttention is not null ? "linear attention (no softmax to sharpen)"
                    : L.Conv is not null ? "a convolution (no softmax to sharpen)"
                    : "no softmax attention";
                skipped.Add(new SharpenSkip(l, what));
                continue;
            }
            if (a.Window is { } w && w < length && !windowed)
            {
                skipped.Add(new SharpenSkip(l, $"windowed ({w:N0} tokens): never sees the long context (--windowed to include)"));
                continue;
            }
            if (a.QkClip is not null)
            {
                skipped.Add(new SharpenSkip(l, "queries and keys are clipped to a length after any scale"));
                continue;
            }
            SharpenLever? lever = null;
            if (a.QNorm is { } qn)
            {
                lever = new SharpenLever([], SharpenLeverKind.QueryNormGain, qn.Weight, qn.WeightOffset, qn.Width);
            }
            else if (!a.ParameterFreeQkNorm.Q && a.QueryChannelScale is { } qs)
            {
                lever = new SharpenLever([], SharpenLeverKind.QueryChannelScale, qs, 0f, a.QDim);
            }
            else if (!a.ParameterFreeQkNorm.Q)
            {
                lever = new SharpenLever([], SharpenLeverKind.QueryRows, a.QProj, 0f, 0, a.QProjWidth, a.QBias, a.HeadDim, a.OutputGate);
            }
            else if (a.KNorm is { } kn && !a.VFromK)
            {
                lever = new SharpenLever([], SharpenLeverKind.KeyNormGain, kn.Weight, kn.WeightOffset, kn.Width);
            }
            if (lever is null)
            {
                skipped.Add(new SharpenSkip(l, a.VFromK
                    ? "the query is renormalised without a gain, and the values are the keys: no weight scales the logits alone"
                    : "the query and key are renormalised without a gain: no weight scales the logits"));
                continue;
            }
            if (byOperand.TryGetValue(lever.Operand, out var shared))
            {
                shared.Layers.Add(l);
            }
            else
            {
                byOperand[lever.Operand] = (lever, [l]);
                order.Add(lever.Operand);
            }
        }
        var levers = order.Select(o => byOperand[o].Lever with { Layers = byOperand[o].Layers.ToArray() }).ToList();
        return (levers, skipped);
    }

    /// <summary>A gain applied as w + offset, scaled as a whole: the stored w becomes s·(w + offset) − offset,
    /// so the delta is (s − 1)·(w + offset).</summary>
    public static float[] GainDelta(ReadOnlySpan<float> w, float offset, double s)
    {
        var delta = new float[w.Length];
        for (int i = 0; i < w.Length; i++) delta[i] = (float)((s - 1) * (w[i] + offset));
        return delta;
    }

    /// <summary>Whether row <paramref name="row"/> of a q projection is a query row: every row,
    /// or with an output gate the first <paramref name="headDim"/> of each head's 2·headDim.</summary>
    public static bool IsQueryRow(int row, int headDim, bool gated) => !gated || row % (2 * headDim) < headDim;

    /// <summary>The delta that multiplies a [rows × cols] q projection's query rows by s (the gate rows, if any, left).</summary>
    public static float[] RowDelta(ReadOnlySpan<float> w, int rows, int cols, double s, int headDim, bool gated)
    {
        if (w.Length != (long)rows * cols) throw new ArgumentException($"{w.Length} values do not make {rows} × {cols}");
        var delta = new float[w.Length];
        for (int r = 0; r < rows; r++)
        {
            if (!IsQueryRow(r, headDim, gated)) continue;
            for (int c = 0; c < cols; c++) delta[r * cols + c] = (float)((s - 1) * w[r * cols + c]);
        }
        return delta;
    }

    /// <summary>The q bias's delta under the same scale: (s − 1)·b on the query rows.</summary>
    public static float[] BiasDelta(ReadOnlySpan<float> b, double s, int headDim, bool gated)
    {
        var delta = new float[b.Length];
        for (int r = 0; r < b.Length; r++)
        {
            if (IsQueryRow(r, headDim, gated)) delta[r] = (float)((s - 1) * b[r]);
        }
        return delta;
    }
}

/// <summary>A candidate's three numbers: the long probe's and the short probe's mean log p of the
/// right value (higher is better, 0 is certain), and the drift from the unedited model on ordinary
/// prompts (mean KL, lower is better). The top-1 shares are reported, not searched on.</summary>
public sealed record SharpenScore(double Long, double Short, double Drift, double LongTop1 = 0, double ShortTop1 = 0);

/// <summary>Scores a candidate: one scale per lever (1 leaves a lever as it is).</summary>
public interface ISharpenScorer
{
    /// <summary>How many levers a candidate scales.</summary>
    int Units { get; }

    /// <summary>The forward passes one candidate costs (what the budget counts).</summary>
    long PassesPerCandidate { get; }

    SharpenScore Score(IReadOnlyList<double> scales);
}

/// <summary>How the search runs.</summary>
public sealed record SharpenSettings
{
    /// <summary>Scales tried for a group or a layer (1, the unedited value, is always the base).</summary>
    public IReadOnlyList<double> Grid { get; init; } = [0.75, 1.25, 1.5, 1.75, 2.0];

    /// <summary>Contiguous groups of levers searched first.</summary>
    public int Groups { get; init; } = 4;

    /// <summary>How many of the groups that moved (most gain first) are refined a layer at a time.</summary>
    public int Refine { get; init; } = 1;

    /// <summary>One scale for every lever (the one-scalar experiment).</summary>
    public bool Global { get; init; }

    /// <summary>Forward passes the search may spend, the base included.</summary>
    public long Budget { get; init; } = long.MaxValue;

    /// <summary>The largest drift a candidate may have.</summary>
    public double MaxDrift { get; init; } = 0.1;

    /// <summary>How far below the base the short probe's mean log p may fall.</summary>
    public double ShortTolerance { get; init; } = 0.1;

    /// <summary>How much a candidate must raise the long probe's mean log p over the best so far to replace it.</summary>
    public double MinGain { get; init; }
}

/// <summary>One scored candidate. <see cref="Verdict"/> is <c>base</c>, <c>chosen</c> (became the best),
/// <c>no gain</c>, <c>short</c> (the short probe fell past its tolerance) or <c>drift</c>.</summary>
public sealed record SharpenTrial(int Index, string Stage, string What, double Scale, double[] Scales, SharpenScore Score, string Verdict);

/// <summary>What the search found.</summary>
public sealed record SharpenOutcome(double[] Scales, SharpenScore Base, SharpenScore Best, IReadOnlyList<SharpenTrial> Trials,
    long PassesUsed, bool BudgetStopped, IReadOnlyList<(int From, int To)> Groups);

/// <summary>The bounded coordinate search over attention sharpness scales.</summary>
public static class SharpenSearch
{
    /// <summary><paramref name="units"/> levers in <paramref name="groups"/> contiguous groups as even as can be
    /// ([From, To) each; fewer groups when there are fewer levers).</summary>
    public static IReadOnlyList<(int From, int To)> Partition(int units, int groups)
    {
        int g = Math.Max(1, Math.Min(groups, units));
        return Enumerable.Range(0, g).Select(i => ((int)((long)i * units / g), (int)((long)(i + 1) * units / g))).ToList();
    }

    /// <summary>The most candidates a search can score, the base included.</summary>
    public static int CandidateCount(int units, SharpenSettings settings)
    {
        int grid = settings.Grid.Count(v => v != 1.0);
        if (settings.Global || units <= 1) return 1 + grid;
        var groups = Partition(units, settings.Groups);
        int refine = groups.Select(x => x.To - x.From).Where(n => n > 1).OrderDescending().Take(Math.Max(0, settings.Refine)).Sum();
        return 1 + groups.Count * grid + refine * grid;
    }

    public static SharpenOutcome Run(ISharpenScorer scorer, SharpenSettings settings, Action<SharpenTrial>? onTrial = null)
    {
        int units = scorer.Units;
        if (units < 1) throw new ArgumentException("nothing to scale: the model has no lever");
        var grid = settings.Grid.Where(v => v > 0).Distinct().ToList();
        var trials = new List<SharpenTrial>();
        long used = 0;
        bool stopped = false;
        var current = Enumerable.Repeat(1.0, units).ToArray();

        if (scorer.PassesPerCandidate > settings.Budget)
        {
            throw new ArgumentException($"the budget ({settings.Budget:N0} passes) does not cover one candidate ({scorer.PassesPerCandidate:N0})");
        }
        used += scorer.PassesPerCandidate;
        var baseScore = scorer.Score(current);
        var baseTrial = new SharpenTrial(0, "base", "as shipped", 1, current.ToArray(), baseScore, "base");
        trials.Add(baseTrial);
        onTrial?.Invoke(baseTrial);
        var best = baseScore;

        string Guard(SharpenScore s) =>
            s.Short < baseScore.Short - settings.ShortTolerance ? "short"
            : s.Drift > settings.MaxDrift ? "drift"
            : "";

        // Each value of the grid for the levers in [from, to), the rest as they stand; the best that
        // passes the guards and beats the best so far by MinGain is kept. Returns the gain.
        double Sweep(string stage, string what, int from, int to)
        {
            int chosen = -1;
            double gainFrom = best.Long;
            var stageTrials = new List<int>();
            foreach (double v in grid)
            {
                if (Enumerable.Range(from, to - from).All(u => current[u] == v)) continue;
                if (used + scorer.PassesPerCandidate > settings.Budget)
                {
                    stopped = true;
                    break;
                }
                var scales = current.ToArray();
                for (int u = from; u < to; u++) scales[u] = v;
                used += scorer.PassesPerCandidate;
                var score = scorer.Score(scales);
                string guard = Guard(score);
                var trial = new SharpenTrial(trials.Count, stage, what, v, scales, score, guard.Length > 0 ? guard : "no gain");
                trials.Add(trial);
                stageTrials.Add(trial.Index);
                if (guard.Length == 0 && score.Long > (chosen < 0 ? best.Long + settings.MinGain : trials[chosen].Score.Long))
                {
                    chosen = trial.Index;
                }
            }
            foreach (int i in stageTrials) onTrial?.Invoke(trials[i] with { Verdict = i == chosen ? "chosen" : trials[i].Verdict });
            if (chosen < 0) return 0;
            trials[chosen] = trials[chosen] with { Verdict = "chosen" };
            current = trials[chosen].Scales.ToArray();
            best = trials[chosen].Score;
            return best.Long - gainFrom;
        }

        IReadOnlyList<(int From, int To)> groups = settings.Global || units == 1 ? [(0, units)] : Partition(units, settings.Groups);
        var gains = new List<(int Group, double Gain)>();
        for (int g = 0; g < groups.Count && !stopped; g++)
        {
            var (from, to) = groups[g];
            string what = settings.Global ? "every lever" : $"levers {from}-{to - 1}";
            double gain = Sweep(settings.Global ? "global" : "group", what, from, to);
            if (gain > 0) gains.Add((g, gain));
        }
        if (!settings.Global)
        {
            foreach (var (g, _) in gains.OrderByDescending(x => x.Gain).ThenBy(x => x.Group).Take(Math.Max(0, settings.Refine)))
            {
                var (from, to) = groups[g];
                if (to - from < 2) continue;
                for (int u = from; u < to && !stopped; u++)
                {
                    Sweep("layer", $"lever {u}", u, u + 1);
                }
            }
        }
        return new SharpenOutcome(current, baseScore, best, trials, used, stopped, groups);
    }
}
