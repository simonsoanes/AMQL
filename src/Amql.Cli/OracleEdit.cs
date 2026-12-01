using System.Globalization;

namespace Amql.Cli;

// distil oracle: an Entail program as the teacher of the model it runs beside.
//
// A program beside a model decides some tokens for it: it says one (the token
// that closes a reasoning block once the text circles, a note to itself every
// so many tokens) or rules one out. Every such decision is a labelled example
// made of the model's own text: at this row, after everything written so far,
// the next token should have been this one and the model would have written
// that one. The rows where the program said nothing are labelled too: there the
// model's own choice was right. `entail oracle` writes these traces.
//
// The fit moves the decisions into the weights with no backward pass. At a
// decision row the residual before the final norm is h, and the logits are
// head(norm(h)). The direction in which h raises the wanted token's logit over
// its strongest rival fastest is the gradient of that difference, which the
// final norm and two rows of the head give in closed form. The target is h moved
// along it far enough for the wanted token to lead by a margin (to first order).
// The held rows' targets are their own residuals. The joint solve of the fact
// edit (FactSolver) then finds the smallest change to the edited layers' mixer
// output projections that gives each decision row its step and holds the rest,
// weighed against ordinary text's Gram. Rounds measure again and solve for what
// is still short, so the first-order target only has to point the right way.

/// <summary>At <paramref name="Row"/> of a trace the program chose <paramref name="Token"/>;
/// the model alone would have written <paramref name="Own"/>.</summary>
public sealed record OracleAct(int Row, int Token, int Own);

/// <summary>One reply written beside the program: its tokens (prompt and reply), the rows
/// where the program decided, and rows where it did not, to be held as they are.</summary>
public sealed record OracleTrace(int[] Ids, IReadOnlyList<OracleAct> Acts, int[] HeldRows)
{
    /// <summary>
    /// Rows of a trace to hold: where the program was silent though the row looks like one
    /// where it acted (the same token was just written), nearest the acts first, then rows
    /// spread evenly over the reply. <paramref name="from"/> is the first row of the reply.
    /// </summary>
    public static int[] ChooseHeld(int[] ids, IReadOnlyList<OracleAct> acts, int from, int alike, int spread)
    {
        var acted = acts.Select(a => a.Row).ToHashSet();
        var triggers = acts.Select(a => ids[a.Row]).ToHashSet();
        int last = ids.Length - 2;   // the last row that predicts a token of the trace
        var chosen = new SortedSet<int>();
        // The rows most like an act row are the ones that tell "now" from "not yet".
        var same = Enumerable.Range(from, Math.Max(0, last - from + 1)).Where(r => !acted.Contains(r) && triggers.Contains(ids[r])).ToList();
        foreach (int r in same.OrderBy(r => acts.Min(a => Math.Abs(a.Row - r))).Take(alike))
        {
            chosen.Add(r);
        }
        var others = Enumerable.Range(from, Math.Max(0, last - from + 1)).Where(r => !acted.Contains(r) && !chosen.Contains(r)).ToList();
        for (int i = 0; i < spread && others.Count > 0; i++)
        {
            chosen.Add(others[(int)((long)i * others.Count / spread)]);
        }
        return chosen.ToArray();
    }
}

/// <summary>What the fit needs of the model's last step: how the residual before the final
/// norm must move for one token's logit to gain on another's.</summary>
public interface IOracleHead
{
    /// <summary>The gradient, with respect to the residual, of logit(<paramref name="token"/>) − logit(<paramref name="rival"/>).</summary>
    double[] Direction(ReadOnlySpan<float> residual, int token, int rival);
}

/// <summary>A final norm (RMS or layer norm, y = (x − mean)/σ · (g + offset) + b) followed by a
/// linear head: the gradient of a logit difference through both.</summary>
public sealed class NormHead(float[] gain, float weightOffset, bool centred, double eps, Func<int, ReadOnlyMemory<float>> headRow, double logitScale = 1) : IOracleHead
{
    public double[] Direction(ReadOnlySpan<float> x, int token, int rival)
    {
        int d = x.Length;
        var ut = headRow(token).Span;
        var ur = headRow(rival).Span;
        // v = ∂(logit difference)/∂y, with y the normalised residual before the gain.
        var v = new double[d];
        for (int i = 0; i < d; i++) v[i] = logitScale * (gain[i] + weightOffset) * ((double)ut[i] - ur[i]);
        double mean = 0;
        if (centred)
        {
            for (int i = 0; i < d; i++) mean += x[i];
            mean /= d;
        }
        double square = 0, cv = 0;
        for (int i = 0; i < d; i++)
        {
            double c = x[i] - mean;
            square += c * c;
            cv += c * v[i];
        }
        double sigma = Math.Sqrt(square / d + eps);
        // y = c/σ: ∂(v·y)/∂c = v/σ − c (c·v)/(d σ³); centring then takes the mean out.
        var g = new double[d];
        double gMean = 0;
        for (int i = 0; i < d; i++)
        {
            g[i] = v[i] / sigma - (x[i] - mean) * cv / (d * sigma * sigma * sigma);
            gMean += g[i];
        }
        if (centred)
        {
            gMean /= d;
            for (int i = 0; i < d; i++) g[i] -= gMean;
        }
        return g;
    }
}

public sealed record OracleOptions(int Rounds = 3, double Margin = 2, double HeldWeight = 1, double GeneralWeight = 1, double Ridge = 0.01, double MaxStep = 0.5);

/// <summary>How a set of traces reads: decisions the model makes by itself, held rows that
/// keep their first choice, held rows whose first choice has become a program's token, and
/// the held rows' mean KL from the unedited model.</summary>
public readonly record struct OracleScore(int Taken, int Acts, int Kept, int Held, int FalseActs, double MeanKl, double MeanMargin)
{
    /// <summary>Decisions taken less held rows lost: what a round is judged by.</summary>
    public int Net => Taken - (Held - Kept);

    /// <summary>Held rows lost that count as none: one in a hundred.</summary>
    public bool FewLost => Held - Kept <= Math.Max(2, Held / 100);

    /// <summary>More decisions taken net of rows lost wins. While no round has taken a decision, the
    /// one that has brought them nearest wins, so long as it has lost next to nothing: progress that
    /// has not yet crossed over is still progress the next round builds on.</summary>
    public bool Beats(OracleScore other)
    {
        if (Taken == 0 && other.Taken == 0 && FewLost && other.FewLost)
        {
            return MeanMargin > other.MeanMargin + 1e-9;
        }
        return Net != other.Net ? Net > other.Net : MeanKl < other.MeanKl - 1e-12;
    }

    public string Text => string.Create(CultureInfo.InvariantCulture,
        $"{Taken}/{Acts} decisions the model makes alone (mean margin {MeanMargin:F2}); {Kept}/{Held} other rows keep their first choice, {FalseActs} now choose a program's token, KL {MeanKl:F4}");
}

public sealed record OracleResult(Dictionary<int, float[]> Deltas, OracleScore Before, OracleScore After, int KeptRound, int Solves);

public static class OracleEditor
{
    private sealed record Reading(FactRowReading[] Acts, FactRowReading[] Held);

    private static List<Reading> Read(IFactModel model, IReadOnlyList<OracleTrace> traces, FactRead what)
    {
        var result = new List<Reading>(traces.Count);
        foreach (var t in traces)
        {
            var rows = t.Acts.Select(a => a.Row).Concat(t.HeldRows).Distinct().OrderBy(r => r).ToArray();
            var read = model.Read(t.Ids, rows, what);
            FactRowReading At(int row) => read[Array.BinarySearch(rows, row)];
            result.Add(new Reading(t.Acts.Select(a => At(a.Row)).ToArray(), t.HeldRows.Select(At).ToArray()));
        }
        return result;
    }

    private static int ArgMax(float[] logits, int except = -1)
    {
        int best = -1;
        for (int i = 0; i < logits.Length; i++)
        {
            if (i != except && (best < 0 || logits[i] > logits[best])) best = i;
        }
        return best;
    }

    /// <summary>The held rows' log-softmax under the unedited model: what later readings are compared with.</summary>
    public static List<float[][]> Baseline(IFactModel model, IReadOnlyList<OracleTrace> traces) =>
        Read(model, traces, FactRead.Logits).Select(r => r.Held.Select(h => FactProbeScore.LogSoftmaxOf(h.Logits)).ToArray()).ToList();

    /// <summary>Reads the traces under the model's current patch.</summary>
    public static OracleScore Measure(IFactModel model, IReadOnlyList<OracleTrace> traces, List<float[][]> baseline) =>
        Score(traces, Read(model, traces, FactRead.Logits), baseline);

    private static OracleScore Score(IReadOnlyList<OracleTrace> traces, List<Reading> read, List<float[][]> baseline)
    {
        int taken = 0, acts = 0, kept = 0, held = 0, falseActs = 0;
        double kl = 0, margin = 0;
        for (int ti = 0; ti < traces.Count; ti++)
        {
            var t = traces[ti];
            var programme = t.Acts.Select(a => a.Token).ToHashSet();
            for (int a = 0; a < t.Acts.Count; a++)
            {
                var logits = read[ti].Acts[a].Logits;
                int token = t.Acts[a].Token;
                double m = logits[token] - logits[ArgMax(logits, token)];
                margin += m;
                taken += m > 0 ? 1 : 0;
                acts++;
            }
            for (int h = 0; h < t.HeldRows.Length; h++)
            {
                var now = FactProbeScore.LogSoftmaxOf(read[ti].Held[h].Logits);
                var was = baseline[ti][h];
                int top = ArgMax(now), topWas = ArgMax(was);
                kept += top == topWas ? 1 : 0;
                falseActs += top != topWas && programme.Contains(top) ? 1 : 0;
                kl += FactProbeScore.Kl(was, now);
                held++;
            }
        }
        return new OracleScore(taken, acts, kept, held, falseActs, held == 0 ? 0 : kl / held, acts == 0 ? 0 : margin / acts);
    }

    public static OracleResult Run(IFactModel model, IOracleHead head, IReadOnlyList<OracleTrace> traces, OracleOptions options, Action<string> log)
    {
        var layers = model.Layers;
        int d = model.OutputWidth;
        var total = new Dictionary<int, float[]>();
        List<float[][]>? baseline = null;
        List<double[][]>? heldBase = null;   // per trace, per held row: the unedited residual
        OracleScore before = default, lastScore = default;
        (int Round, Dictionary<int, float[]> Patch, OracleScore Score)? best = null;
        int solves = 0, lastRound = 0;

        for (int round = 0; ; round++)
        {
            if (round > 0) model.SetPatch(total);
            var read = Read(model, traces, FactRead.Keys | FactRead.Residual);
            if (round == 0)
            {
                baseline = read.Select(r => r.Held.Select(h => FactProbeScore.LogSoftmaxOf(h.Logits)).ToArray()).ToList();
                heldBase = read.Select(r => r.Held.Select(h => Array.ConvertAll(h.Residual!, v => (double)v)).ToArray()).ToList();
            }
            var score = Score(traces, read, baseline!);
            log($"round {round}: {score.Text}");
            if (round == 0)
            {
                before = score;
                if (score.Acts == 0)
                {
                    log("the traces hold no decision of a program: nothing to fit");
                    return new OracleResult(total, before, before, 0, 0);
                }
            }
            else
            {
                if (best is null || score.Beats(best.Value.Score))
                {
                    best = (round, total.ToDictionary(x => x.Key, x => (float[])x.Value.Clone()), score);
                }
                (lastRound, lastScore) = (round, score);
            }
            if (round >= options.Rounds) break;

            // Each decision row's step: along the gradient of its lead, as far as the margin asks.
            var steps = new List<(FactRowReading Row, double[] Step)>();
            int short_ = 0;
            for (int ti = 0; ti < traces.Count; ti++)
            {
                for (int a = 0; a < traces[ti].Acts.Count; a++)
                {
                    var rd = read[ti].Acts[a];
                    int token = traces[ti].Acts[a].Token;
                    int rival = ArgMax(rd.Logits, token);
                    double need = options.Margin - (rd.Logits[token] - rd.Logits[rival]);
                    var step = new double[d];
                    if (need > 0)
                    {
                        var g = head.Direction(rd.Residual!, token, rival);
                        double gg = g.Sum(v => v * v);
                        if (gg > 0)
                        {
                            double scale = need / gg;
                            // No further than a share of the residual's own length: past that the first order says little.
                            double length = Math.Sqrt(gg) * scale, limit = options.MaxStep * Math.Sqrt(rd.Residual!.Sum(v => (double)v * v));
                            if (length > limit) scale *= limit / length;
                            for (int o = 0; o < d; o++) step[o] = g[o] * scale;
                            short_++;
                        }
                    }
                    steps.Add((rd, step));
                }
            }
            if (short_ == 0)
            {
                log("every decision already leads by the margin");
                break;
            }

            int share = layers.Count;
            foreach (int l in layers)
            {
                int k = model.KeyWidth(l);
                var rows = new List<FactSolver.Row>();
                double stepSq = 0;
                foreach (var (rd, step) in steps)
                {
                    var r = Array.ConvertAll(step, v => v / share);
                    stepSq += r.Sum(v => v * v);
                    // A decision that already leads is held where it is, like any other row.
                    rows.Add(new FactSolver.Row(rd.Keys[l], r, 1));
                }
                for (int ti = 0; ti < traces.Count; ti++)
                {
                    for (int h = 0; h < traces[ti].HeldRows.Length; h++)
                    {
                        var rd = read[ti].Held[h];
                        var hb = heldBase![ti][h];
                        var r = new double[d];
                        for (int o = 0; o < d; o++) r[o] = (hb[o] - rd.Residual![o]) / share;
                        rows.Add(new FactSolver.Row(rd.Keys[l], r, options.HeldWeight));
                    }
                }
                var general = model.GeneralGram(l);
                var solution = FactSolver.Solve(rows, k, general?.Gram, general?.Rows ?? 0, options.GeneralWeight, options.Ridge, steps.Count);
                var dense = solution.Dense(d, k, model.OutputScale(l));
                if (!total.TryGetValue(l, out var acc)) total[l] = acc = new float[dense.Length];
                for (long i = 0; i < dense.LongLength; i++) acc[i] += dense[i];

                double got = 0;
                int counted = 0;
                foreach (var row in rows.Take(steps.Count))
                {
                    double tt = row.Target!.Sum(v => v * v);
                    if (tt == 0) continue;
                    got += solution.Apply(row.Key).Zip(row.Target!, (a, b) => a * b).Sum() / tt;
                    counted++;
                }
                double stepRms = Math.Sqrt(stepSq / Math.Max(1, counted));
                // The move of ordinary rows costs the square of the live rows: reported while that is small.
                string generalText = solution.Targets.Count > 256 ? "" : general is { } g2 ? string.Create(CultureInfo.InvariantCulture,
                    $", ordinary rows move {solution.GeneralMove(g2.Gram, g2.Rows) / Math.Max(1e-30, stepRms):P1} of a step") : ", no ordinary-text Gram";
                log(string.Create(CultureInfo.InvariantCulture,
                    $"  layer {l,3}: decision rows get {got / Math.Max(1, counted):P0} of their step (RMS {stepRms:G3}){generalText}"));
            }
            solves++;
        }
        if (best is not { } b) return new OracleResult(total, before, before, 0, solves);
        if (b.Round != lastRound)
        {
            log($"keeping round {b.Round}'s patch, not round {lastRound}'s (the last): {b.Score.Taken} taken and {b.Score.Held - b.Score.Kept} rows lost against {lastScore.Taken} and {lastScore.Held - lastScore.Kept}");
            model.SetPatch(b.Patch);
        }
        return new OracleResult(b.Patch, before, b.Score, b.Round, solves);
    }
}
