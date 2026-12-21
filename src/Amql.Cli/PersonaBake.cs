using System.Globalization;
using Amql.Inference;
using Amql.Persona;

namespace Amql.Cli;

// ── persona bake: the persona point written into the weights in closed form ────────────────────────────────────────
//
// docs/persona-vectors.md, section 4 D. The persona point at one tap T is the shift Δ = V̂ᵀa of the Gram solve
// (section 3): the smallest residual shift that moves every trait's projection by its target, holds included. Writing
// it into the weights is the edit distil refuse makes (RankOneEdit), with:
//   - the rows: the chosen rows (by default the response rows) of the persona exchanges, the reply teacher-forced;
//   - the amount: every row should gain Δ at T (the shift form of section 4 A: each row keeps its own content), shared
//     out over the edited layers;
//   - the keep set: the neutral exchanges' rows, whose Gram holds them in place (when the spec's "neutral" is base).
// Δ = Σ_i (v̂_i·Δ) d_i with d_i the dual basis of the trait directions (v̂_j·d_i = δ_ij), so the edit is written per
// trait, ΔW = Σ_i d_i w_iᵀ, every w_i from the same system: in the first round each row is short of every trait's
// target by the whole of it and the edit is exactly the rank-one ΔW = Δ̂ wᵀ of refuse's solve (a hold asks nothing).
// Later layers respond to an edit, so each further round measures every trait's projection on each row under the
// patch and asks for what is still short or over (signed), per trait: a hold that drifted is pulled back, which a
// single direction could not do. The other hidden − k directions are not constrained, as in section 4 A. The model is
// behind IBakeModel, so the loop is tested on a synthetic linear model; the CLI's is the GPU engine (EngineBakeModel).

/// <summary>One exchange as token ids: the prompt (through any reply lead) and the reply, teacher-forced.</summary>
public sealed record BakeSequence(int[] Prompt, int[] Reply);

/// <summary>A pass's chosen rows: for each, the residual at the bake tap and every edited layer's key.</summary>
public sealed class BakeCapture
{
    public List<float[]> Residual { get; } = new();

    public Dictionary<int, List<float[]>> Keys { get; } = new();
}

/// <summary>A model as bake sees it, with each edited layer's weight delta (hidden × key width, row-major) in place.</summary>
public interface IBakeModel : IDisposable
{
    /// <summary>The rows of kind <paramref name="rows"/> (<c>response</c>, <c>response+first</c>, <c>last-prompt</c>).</summary>
    BakeCapture Capture(BakeSequence sequence, string rows);
}

/// <summary>The solve's settings: at most <see cref="Rounds"/> solves (each measured first), the share of each row's
/// shortfall asked for (<see cref="Strength"/>), the keep set's weight μ, the relative ridge ρ, and the shortfall of the
/// fitted rows' mean shift (a share of |Δ|) at which the rounds stop early.</summary>
public sealed record BakeOptions(int Rounds = 8, double Strength = 1, double KeepWeight = 1, double Ridge = 0.01, double Tolerance = 0.02);

/// <summary>One measurement of the fitted rows: the mean move along Δ̂ as a share of |Δ|; how far the rows' mean shift is
/// from Δ (|Σ_i mean short_i d_i|, a share of |Δ|: what the rounds stop on); the mean over rows of each row's own
/// distance from its target (the same, row by row: rows differ, and one edit cannot fit them all); and each trait's
/// mean move as a share of its target's (NaN for a hold, whose mean move is in <see cref="HoldDrift"/>, a share of |Δ|).</summary>
public sealed record BakeMeasure(int Round, double MovedShare, double MeanShortShare, double RowShortShare, int Rows, double[] TraitShare, double[] HoldDrift);

/// <summary>What bake aims at, at one tap: each trait's unit direction (the readout), the move of its projection the
/// persona asks for, the dual basis the edit writes along, and Δ itself.</summary>
public sealed class BakeTarget
{
    public required string[] Traits { get; init; }

    /// <summary>v̂_i.</summary>
    public required double[][] Readout { get; init; }

    /// <summary>v̂_i·Δ: g_i c_i in gap units, c_i in raw.</summary>
    public required double[] Amounts { get; init; }

    /// <summary>d_i, with v̂_j·d_i = δ_ij.</summary>
    public required double[][] Directions { get; init; }

    public required double[] Shift { get; init; }

    public int Hidden => Shift.Length;

    /// <summary>The target of a solved persona point (PersonaMath.Solve) at its tap.</summary>
    public static BakeTarget From(PersonaShift point, PersonaVectors vectors)
    {
        int k = point.Traits.Length;
        var readout = point.Traits.Select(t => vectors[t].Direction(point.TapIndex)).ToArray();
        var g = PersonaMath.Gram(readout);
        var directions = new double[k][];
        for (int i = 0; i < k; i++)
        {
            var e = new double[k];
            e[i] = 1;
            var col = PersonaMath.CholeskySolve(g, e) ?? throw new PersonaSpecException("the traits' Gram is not positive definite at the bake tap");
            var d = new double[point.Shift.Length];
            for (int j = 0; j < k; j++)
            {
                for (int h = 0; h < d.Length; h++) d[h] += col[j] * readout[j][h];
            }
            directions[i] = d;
        }
        return new BakeTarget
        {
            Traits = point.Traits,
            Readout = readout,
            Amounts = readout.Select(v => PersonaMath.Dot(v, point.Shift)).ToArray(),
            Directions = directions,
            Shift = point.Shift,
        };
    }
}

public sealed class BakeResult
{
    public required BakeTarget Target { get; init; }

    /// <summary>|Δ|.</summary>
    public required double Amount { get; init; }

    /// <summary>Each edited layer's w_i, one a trait (ΔW = Σ_i d_i w_iᵀ).</summary>
    public required Dictionary<int, double[][]> Weights { get; init; }

    /// <summary>The fitted rows measured before each solve, and once more after the last.</summary>
    public List<BakeMeasure> Measures { get; } = new();
}

public static class PersonaBake
{
    /// <summary>
    /// The rounds: open the model under the current patch (the first is the base), measure the fitted rows against the
    /// base, stop when the rows' mean shift is within tolerance of Δ, else solve each layer for its share of every row's
    /// shortfall on every trait and add it. After the last solve the fitted rows are measured once more. The layers after
    /// an edit respond to it, so a step can overshoot: a step that leaves the mean shift further from Δ than before it
    /// is halved (w is linear in the amounts for the system it was solved in, so half the step is half the increment),
    /// up to <see cref="MaxHalvings"/> times, and then taken back whole, which ends the rounds.
    /// </summary>
    public static BakeResult Run(Func<IReadOnlyDictionary<int, float[]>, IBakeModel> open, BakeTarget target, IReadOnlyList<int> layers,
        IReadOnlyList<BakeSequence> fit, IReadOnlyList<BakeSequence> keep, string rows, BakeOptions options, Action<string>? log = null)
    {
        double amount = PersonaMath.Norm(target.Shift);
        if (!(amount > 0))
        {
            throw new PersonaSpecException("the persona's shift at the bake tap is zero: every target is where the base is, so there is nothing to bake");
        }
        if (fit.Count == 0)
        {
            throw new PersonaSpecException("no persona exchanges to fit on");
        }
        int k = target.Traits.Length;
        var u = target.Shift.Select(x => x / amount).ToArray();
        var weights = new Dictionary<int, double[][]>();
        var result = new BakeResult { Target = target, Amount = amount, Weights = weights };
        double[][]? baseRead = null;
        double[]? baseAlong = null;
        BakeMeasure? before = null;                    // the measure before the last step
        Dictionary<int, double[][]>? step = null;      // the last step, as it now stands in the weights
        int halvings = 0;
        void AddStep(double scale)
        {
            foreach (var (l, inc) in step!)
            {
                var have = weights[l];
                for (int i = 0; i < inc.Length; i++)
                {
                    for (int j = 0; j < inc[i].Length; j++) have[i][j] += scale * inc[i][j];
                }
            }
        }
        for (int round = 1; round <= options.Rounds + 1; round++)
        {
            using var model = open(Deltas(target, weights));
            var (residuals, keys) = Flatten(fit.Select(s => model.Capture(s, rows)), layers);
            if (residuals.Count == 0)
            {
                throw new PersonaSpecException($"the persona exchanges gave no {rows} rows");
            }
            var read = residuals.Select(r => target.Readout.Select(v => PersonaMath.Dot(r, v)).ToArray()).ToArray();
            var along = residuals.Select(r => PersonaMath.Dot(r, u)).ToArray();
            baseRead ??= read;
            baseAlong ??= along;
            // short[i][r]: how far row r is from trait i's target move (signed).
            var shortfall = Enumerable.Range(0, k).Select(i => read.Select((p, r) => target.Amounts[i] - (p[i] - baseRead[r][i])).ToArray()).ToArray();
            var m = Measure(round, target, amount, read, along, baseRead, baseAlong, shortfall);
            result.Measures.Add(m);
            log?.Invoke(Describe(m, target, amount));
            if (before is not null && step is not null && m.MeanShortShare > before.MeanShortShare)
            {
                if (halvings == MaxHalvings || round == options.Rounds + 1)
                {
                    AddStep(-1);
                    result.Measures.Add(before with { Round = round + 1 });
                    log?.Invoke($"that step left the fitted rows further from the target than before it: taken back; the patch is the one measured {(before.Round == 1 ? "at the base" : $"after round {before.Round - 1}")}");
                    break;
                }
                halvings++;
                AddStep(-0.5);
                foreach (var inc in step.Values)
                {
                    foreach (var col in inc) for (int j = 0; j < col.Length; j++) col[j] *= 0.5;
                }
                log?.Invoke("that step left the fitted rows further from the target than before it: halved");
                continue;
            }
            if (round == options.Rounds + 1 || m.MeanShortShare <= options.Tolerance)
            {
                break;
            }
            before = m;
            halvings = 0;
            var (_, keepKeys) = Flatten(keep.Select(s => model.Capture(s, rows)), layers);
            var share = shortfall.Select(col => col.Select(x => options.Strength * x / layers.Count).ToArray()).ToList();
            step = new Dictionary<int, double[][]>();
            foreach (int l in layers)
            {
                var kl = keys[l];
                int width = kl[0].Length;
                float[]? gram = null;
                long gramRows = keepKeys[l].Count;
                if (gramRows > 0)
                {
                    var g = new double[(long)width * width];
                    RankOneEdit.AccumulateGram(g, keepKeys[l], width);
                    gram = g.Select(x => (float)x).ToArray();
                }
                step[l] = RankOneEdit.SolveColumns(kl, share, [], gram, gramRows, options.KeepWeight, options.Ridge, width);
                if (!weights.ContainsKey(l))
                {
                    weights[l] = step[l].Select(c => new double[c.Length]).ToArray();
                }
            }
            AddStep(1);
        }
        return result;
    }

    /// <summary>How many times a step that made things worse is halved before it is taken back.</summary>
    public const int MaxHalvings = 4;

    private static BakeMeasure Measure(int round, BakeTarget target, double amount, double[][] read, double[] along, double[][] baseRead,
        double[] baseAlong, double[][] shortfall)
    {
        int k = target.Traits.Length;
        double shortLength = 0;
        var vec = new double[target.Hidden];
        for (int r = 0; r < read.Length; r++)
        {
            Array.Clear(vec);
            for (int i = 0; i < k; i++)
            {
                double s = shortfall[i][r];
                var d = target.Directions[i];
                for (int h = 0; h < vec.Length; h++) vec[h] += s * d[h];
            }
            shortLength += PersonaMath.Norm(vec);
        }
        var traitShare = new double[k];
        var holdDrift = new double[k];
        for (int i = 0; i < k; i++)
        {
            double mean = read.Select((p, r) => p[i] - baseRead[r][i]).Average();
            bool hold = Math.Abs(target.Amounts[i]) <= 1e-12 * amount;
            traitShare[i] = hold ? double.NaN : mean / target.Amounts[i];
            holdDrift[i] = hold ? mean / amount : double.NaN;
        }
        Array.Clear(vec);
        for (int i = 0; i < k; i++)
        {
            double s = shortfall[i].Average();
            var d = target.Directions[i];
            for (int h = 0; h < vec.Length; h++) vec[h] += s * d[h];
        }
        return new BakeMeasure(round, along.Select((a, r) => a - baseAlong[r]).Average() / amount, PersonaMath.Norm(vec) / amount,
            shortLength / read.Length / amount, read.Length, traitShare, holdDrift);
    }

    private static string Describe(BakeMeasure m, BakeTarget target, double amount)
    {
        var parts = target.Traits.Select((t, i) => double.IsNaN(m.TraitShare[i])
            ? string.Create(CultureInfo.InvariantCulture, $"{t} held {m.HoldDrift[i]:+0.0%;-0.0%} of |Δ|")
            : string.Create(CultureInfo.InvariantCulture, $"{t} {m.TraitShare[i]:P1}"));
        return string.Create(CultureInfo.InvariantCulture,
            $"{(m.Round == 1 ? "base" : $"after round {m.Round - 1}")}: fitted rows moved {m.MovedShare:P1} of |Δ| = {amount:G4}; their mean is {m.MeanShortShare:P1} of |Δ| from it, a row {m.RowShortShare:P1} ({m.Rows} rows); {string.Join(", ", parts)}");
    }

    /// <summary>Each row's residual and each layer's keys, over every capture in order.</summary>
    private static (List<float[]> Residuals, Dictionary<int, List<float[]>> Keys) Flatten(IEnumerable<BakeCapture> captures, IReadOnlyList<int> layers)
    {
        var residuals = new List<float[]>();
        var keys = layers.ToDictionary(l => l, _ => new List<float[]>());
        foreach (var c in captures)
        {
            foreach (int l in layers)
            {
                var k = c.Keys.TryGetValue(l, out var list) ? list : throw new InvalidOperationException($"the capture has no keys for layer {l}");
                if (k.Count != c.Residual.Count)
                {
                    throw new InvalidOperationException($"layer {l} gave {k.Count} keys for {c.Residual.Count} rows");
                }
                keys[l].AddRange(k);
            }
            residuals.AddRange(c.Residual);
        }
        return (residuals, keys);
    }

    /// <summary>The residual rows at the tap of every sequence, in order.</summary>
    public static List<float[]> Residuals(IBakeModel model, IEnumerable<BakeSequence> sequences, string rows) =>
        sequences.SelectMany(s => model.Capture(s, rows).Residual).ToList();

    /// <summary>
    /// Each trait's mean move between two sets of the same rows, in the spec's units: Σ_r v̂·(after − before) / N, divided
    /// by the gap at the tap unless <paramref name="raw"/>.
    /// </summary>
    public static Dictionary<string, double> TraitShifts(IReadOnlyList<float[]> before, IReadOnlyList<float[]> after, PersonaVectors vectors,
        IEnumerable<string> traits, int tapIndex, bool raw)
    {
        if (before.Count != after.Count)
        {
            throw new ArgumentException("the two sets must be the same rows");
        }
        var result = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (string t in traits)
        {
            var v = vectors[t];
            var dir = v.Direction(tapIndex);
            double unit = raw ? 1 : v.Gap(tapIndex);
            double sum = 0;
            for (int r = 0; r < before.Count; r++)
            {
                sum += PersonaMath.Dot(after[r], dir) - PersonaMath.Dot(before[r], dir);
            }
            result[t] = before.Count == 0 ? double.NaN : sum / before.Count / unit;
        }
        return result;
    }

    /// <summary>The weight deltas of a set of w's: Σ_i d_i w_iᵀ at each layer, [hidden × width] row-major.</summary>
    public static Dictionary<int, float[]> Deltas(BakeTarget target, IReadOnlyDictionary<int, double[][]> weights)
    {
        var deltas = new Dictionary<int, float[]>();
        foreach (var (l, w) in weights)
        {
            var delta = new float[(long)target.Hidden * w[0].Length];
            RankOneEdit.AddOuters(delta, target.Directions, w);
            deltas[l] = delta;
        }
        return deltas;
    }

    /// <summary>The patch's weight deltas.</summary>
    public static Dictionary<int, float[]> Deltas(BakeResult result) => Deltas(result.Target, result.Weights);
}

/// <summary>
/// The GPU engine as a bake model: the prompt prefilled in one chunk, then the reply a token at a time, so the residual
/// tap reports each reply token's row at the bake tap; the mixer input tap reports each edited layer's projection
/// input, kept per visit so a key can read its output conv's lags. A layer's key is the sum over its visits that reach
/// the tap (as distil refuse's).
/// </summary>
public sealed class EngineBakeModel(DecodeSession session, GpuEngine engine, MixerEditLayout layout) : IBakeModel
{
    private readonly Dictionary<int, int> _visitLayer = layout.VisitLayer();

    public BakeCapture Capture(BakeSequence sequence, string rows)
    {
        var capture = new BakeCapture();
        foreach (int l in layout.Layers)
        {
            capture.Keys[l] = new List<float[]>();
        }
        var history = _visitLayer.Keys.ToDictionary(v => v, _ => new List<float[]>());
        float[]? residual = null;
        engine.MixerInputRows = layout.MaxLags;
        engine.ResidualTap = (i, row) =>
        {
            if (i == layout.TapVisit) residual = row;
        };
        engine.MixerInputTap = (v, got) =>
        {
            if (!_visitLayer.TryGetValue(v, out int l)) return;
            int width = layout.Widths[l];
            for (int at = 0; at + width <= got.Length; at += width)
            {
                history[v].Add(got.AsSpan(at, width).ToArray());
            }
        };
        void Add()
        {
            capture.Residual.Add(residual ?? throw new CliException($"the engine did not report tap {layout.TapVisit}'s residual"));
            foreach (int l in layout.Layers)
            {
                var lags = layout.Lags[l];
                var key = new float[layout.Widths[l]];
                foreach (int v in layout.VisitsOf[l])
                {
                    var h = history[v];
                    for (int j = 0; j < Math.Min(lags.Length, h.Count); j++)
                    {
                        var row = h[h.Count - 1 - j];
                        for (int i = 0; i < key.Length; i++) key[i] += (float)(lags[j] * row[i]);
                    }
                }
                capture.Keys[l].Add(key);
            }
        }
        var seq = engine.NewSequence();
        try
        {
            residual = null;
            engine.Prefill(seq, sequence.Prompt);
            if (rows is "last-prompt" or "response+first")
            {
                Add();
            }
            if (rows != "last-prompt")
            {
                foreach (int token in sequence.Reply)
                {
                    residual = null;
                    engine.Prefill(seq, [token]);
                    Add();
                }
            }
        }
        finally
        {
            engine.ResidualTap = null;
            engine.MixerInputTap = null;
            engine.Release(seq);
        }
        return capture;
    }

    public void Dispose() => session.Dispose();
}
