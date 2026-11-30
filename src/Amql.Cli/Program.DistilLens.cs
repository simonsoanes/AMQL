using System.Globalization;
using System.Numerics;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil lens: how early can the model's choice be read? ───────────────────
//
// A model that drafts for itself runs its first layers only, reads a token from the residual there,
// and lets the whole model check a few such tokens in one pass. Whether that pays is one number per
// depth: how often the token read early is the one the model goes on to choose. This measures it.
//
// The text is run a token at a time and the residual after each chosen depth is kept beside the
// last one (the residual the final norm reads). For each depth an affine map is fitted in closed
// form, by ridge least squares on the first positions, from the residual there to the last:
//
//     M = argmin Σ‖(y − ȳ) − M(x − x̄)‖² + λ‖M‖²,     ŷ = ȳ + M(x − x̄)
//
// and on the positions held out, ŷ goes through the final norm and the head, and its first choice
// is compared with the model's own. A draft reads the head's first rows only (--vocab), so a rarer
// choice counts as a miss here too. "plain" is the same reading with no map (the residual as it
// stands), which shows what the map adds. "sure" is the share of positions where the early reading
// gives its choice at least --floor, and "right" how often it is right there: a drafter checks only
// those.
//
// The last column is an estimate, not a timing. A draft at a depth costs that share of a step, a
// row of the verify --row-cost of one, and drafts follow one another while each is sure.

internal static partial class Program
{
    // distil lens <container> --text <corpus.txt> [--sample 12288] [--eval 2048] [--window 512]
    //   [--depths 3,7,11] [--previous] [--ridge 1e-2] [--vocab 32768] [--floor 0.45] [--row-cost 0.1]
    private static int DistilLens(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil lens requires a container directory");
        string textPath = OptionValue(args, "--text") ?? throw new CliException("--text <corpus.txt> is required");
        int sample = IntOption(args, "--sample", 12288), eval = IntOption(args, "--eval", 2048), window = IntOption(args, "--window", 512);
        double ridge = DoubleOption(args, "--ridge", 1e-2), floor = DoubleOption(args, "--floor", DraftPace.Floor);
        double rowCost = DoubleOption(args, "--row-cost", 0.1);
        bool previous = HasOption(args, "--previous");
        var tokens = Tokenizer(dir).EncodeToIds(File.ReadAllText(textPath));
        int n = Math.Min(sample, tokens.Count);
        if (eval < 1 || n - eval < 2)
        {
            throw new CliException($"the text gives {n} positions, which leaves none to fit on after {eval} held out");
        }

        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, plan) = DistilEngine(store, container, args);
        using var _s = session;
        var norm = plan.FinalNorm ?? throw new CliException("distil lens reads a final norm, and this model ends in a mixer over several streams");
        var output = plan.Output ?? throw new CliException("the model has no output head");
        int d = plan.HiddenSize, taps = plan.Schedule.Count, last = taps - 1;
        int vocab = Math.Min(IntOption(args, "--vocab", engine.DraftVocab), output.VocabSize);
        int[] depths = OptionValue(args, "--depths") is { } list
            ? list.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => int.Parse(x, CultureInfo.InvariantCulture)).Distinct().Order().ToArray()
            : Enumerable.Range(1, 7).Select(i => i * taps / 8 - 1).Where(x => x >= 0 && x < last).Distinct().ToArray();
        if (depths.Length == 0 || depths.Any(x => x < -1 || x >= last))
        {
            throw new CliException($"--depths are counted from 0 (-1 is the embeddings) and stop before the last ({last})");
        }

        // The residual at each depth and at the end, and the model's choice, a position a row.
        var x = depths.Select(_ => new float[(long)n * d]).ToArray();
        var y = new float[(long)n * d];
        var truth = new int[n];
        var slot = depths.Select((depth, i) => (depth, i)).ToDictionary(p => p.depth, p => p.i);
        int row = 0;
        engine.ResidualTap = (i, r) =>
        {
            if (slot.TryGetValue(i, out int s)) r.CopyTo(x[s], (long)row * d);
            if (i == last) r.CopyTo(y, (long)row * d);
        };
        try
        {
            for (int start = 0; start < n; start += window)
            {
                var seq = engine.NewSequence();
                try
                {
                    for (int t = start; t < Math.Min(n, start + window); t++, row++)
                    {
                        var logits = engine.Prefill(seq, new[] { tokens[t] });
                        truth[row] = LensMax(logits);
                    }
                }
                finally
                {
                    engine.Release(seq);
                }
                Console.Error.Write($"\rread {row}/{n} positions");
            }
            Console.Error.WriteLine();
        }
        finally
        {
            engine.ResidualTap = null;
        }

        var gain = store.ResolveWidened(norm.Weight).Values;
        var shift = norm.Bias is { } b ? store.ResolveWidened(b).Values : null;
        var head = store.ResolveWidened(output.Projection).Values.AsSpan(0, checked(vocab * d)).ToArray();
        int fit = n - eval;
        var options = new ParallelOptions { MaxDegreeOfParallelism = ComputeBudget.Cores };

        // What the head reads at each row of residuals, and what it chooses among its first rows. A
        // head row is read once for a block of positions, which is what the time goes on.
        const int Block = 16;
        (int[] Tokens, double[] Shares) Read(float[] residuals, int count)
        {
            var chosen = new int[count];
            var shares = new double[count];
            Parallel.For(0, (count + Block - 1) / Block, options, () => (new float[Block * d], new float[(long)Block * vocab]), (block, _, w) =>
            {
                var (normed, logits) = w;
                int from = block * Block, rows = Math.Min(Block, count - from);
                for (int j = 0; j < rows; j++)
                {
                    FinalNormalise(residuals.AsSpan((from + j) * d, d), gain, shift, norm, normed.AsSpan(j * d, d));
                }
                for (int v = 0; v < vocab; v++)
                {
                    var weights = head.AsSpan(v * d, d);
                    for (int j = 0; j < rows; j++)
                    {
                        logits[j * vocab + v] = LensDot(weights, normed.AsSpan(j * d, d));
                    }
                }
                for (int j = 0; j < rows; j++)
                {
                    var mine = logits.AsSpan(j * vocab, vocab);
                    int best = LensMax(mine);
                    double sum = 0;
                    foreach (float l in mine) sum += Math.Exp(l - mine[best]);
                    chosen[from + j] = best;
                    shares[from + j] = 1 / sum;
                }
                return w;
            }, _ => { });
            return (chosen, shares);
        }

        // The head and the norm here must be the model's: its own last residual has to give its own choice.
        var heldTruth = truth.AsSpan(fit, eval).ToArray();
        int inReach = heldTruth.Count(t => t < vocab);
        int own = Read(y.AsSpan(fit * d, eval * d).ToArray(), eval).Tokens.Where((t, i) => t == heldTruth[i]).Count();
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{fit} positions fitted, {eval} held out; {taps} depths; the head's first {vocab} rows hold the model's choice at {100.0 * inReach / eval:F1}% of them"));
        if (own < 0.98 * inReach)
        {
            throw new CliException($"the last residual gives the model's own choice at only {own} of {inReach} positions: the final norm or head here is not what the engine runs");
        }

        var meanY = ColumnMeans(y, fit, d);
        var centredY = Centred(y, fit, d, meanY);
        Console.WriteLine("depth  share   plain  fitted    sure   right   est. speed (drafts)");
        foreach (int depth in depths)
        {
            var xs = x[slot[depth]];
            int plain = Read(xs.AsSpan(fit * d, eval * d).ToArray(), eval).Tokens.Where((t, i) => t == heldTruth[i]).Count();
            int w = d;
            if (previous)
            {
                // Beside the residual here, the last residual of the position before: what the model
                // had made of the text up to there, which a draft has for nothing.
                w = 2 * d;
                var both = new float[(long)n * w];
                for (int i = 0; i < n; i++)
                {
                    xs.AsSpan(i * d, d).CopyTo(both.AsSpan(i * w, d));
                    if (i % window != 0) y.AsSpan((i - 1) * d, d).CopyTo(both.AsSpan(i * w + d, d));
                }
                xs = both;
            }
            var meanX = ColumnMeans(xs, fit, w);
            var m = w == d
                ? LeastSquares.Fit(centredY, Centred(xs, fit, d, meanX), fit, d, ridge)
                : LeastSquares.FitProjection(centredY, Centred(xs, fit, w, meanX), fit, d, w, ridge);
            var held = xs.AsSpan(fit * w, eval * w).ToArray();
            var mapped = new float[eval * d];
            Parallel.For(0, eval, options, () => new float[w], (i, _, centred) =>
            {
                for (int c = 0; c < w; c++) centred[c] = held[i * w + c] - meanX[c];
                for (int r = 0; r < d; r++)
                {
                    mapped[i * d + r] = meanY[r] + LensDot(m.AsSpan(r * w, w), centred);
                }
                return centred;
            }, _ => { });
            var (tokensRead, shares) = Read(mapped, eval);
            int fitted = 0, sure = 0, right = 0;
            for (int i = 0; i < eval; i++)
            {
                bool hit = tokensRead[i] == heldTruth[i];
                fitted += hit ? 1 : 0;
                sure += shares[i] >= floor ? 1 : 0;
                right += shares[i] >= floor && hit ? 1 : 0;
            }
            double cost = (depth + 1.0) / taps, q = (double)sure / eval, p = sure > 0 ? (double)right / sure : 0;
            var (speed, drafts) = Enumerable.Range(1, GpuEngine.MaxDrafts).Select(k => (DraftSpeed(cost, rowCost, q, p, k), k)).Max();
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{depth,5}  {100 * cost,4:F0}%  {100.0 * plain / eval,5:F1}%  {100.0 * fitted / eval,5:F1}%  {100 * q,5:F1}%  {100 * p,5:F1}%   {speed:F2}x ({drafts})"));
        }
        return ExitOk;
    }

    /// <summary>
    /// Tokens a unit of time against plain decode, when up to <paramref name="most"/> drafts are made a
    /// step, each costing <paramref name="cost"/> of a step, each checked (a verify row,
    /// <paramref name="rowCost"/> of a step) only when sure, which it is with chance
    /// <paramref name="sure"/> and then right with chance <paramref name="right"/>. A draft is made only
    /// after ones that were all sure, and kept only after ones that were all right.
    /// </summary>
    internal static double DraftSpeed(double cost, double rowCost, double sure, double right, int most)
    {
        double tokens = 1, time = 1, reach = 1, held = 1;
        for (int i = 0; i < most; i++)
        {
            time += reach * cost;          // made, since every draft before it was sure
            reach *= sure;
            time += reach * rowCost;       // checked, since it is sure too
            held *= sure * right;
            tokens += held;
        }
        return tokens / time;
    }

    private static void FinalNormalise(ReadOnlySpan<float> x, float[] gain, float[]? shift, NormOp norm, Span<float> y)
    {
        int d = x.Length;
        float mean = 0;
        if (norm.Kind == NormType.LayerNorm)
        {
            foreach (float v in x) mean += v / d;
        }
        double square = 0;
        for (int i = 0; i < d; i++) square += (double)(x[i] - mean) * (x[i] - mean);
        float scale = (float)(1 / Math.Sqrt(square / d + norm.Eps));
        for (int i = 0; i < d; i++)
        {
            y[i] = (x[i] - mean) * scale * (gain[i] + norm.WeightOffset) + (shift?[i] ?? 0);
        }
    }

    private static float[] ColumnMeans(float[] rows, int n, int d)
    {
        var sum = new double[d];
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < d; c++) sum[c] += rows[(long)i * d + c];
        }
        return sum.Select(s => (float)(s / n)).ToArray();
    }

    private static float[] Centred(float[] rows, int n, int d, float[] mean)
    {
        var centred = new float[(long)n * d];
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < d; c++) centred[(long)i * d + c] = rows[(long)i * d + c] - mean[c];
        }
        return centred;
    }

    private static int LensMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best]) best = i;
        }
        return best;
    }

    private static float LensDot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var sum = Vector<float>.Zero;
        int i = 0, width = Vector<float>.Count;
        for (; i <= a.Length - width; i += width)
        {
            sum += new Vector<float>(a.Slice(i, width)) * new Vector<float>(b.Slice(i, width));
        }
        float total = Vector.Sum(sum);
        for (; i < a.Length; i++) total += a[i] * b[i];
        return total;
    }
}
