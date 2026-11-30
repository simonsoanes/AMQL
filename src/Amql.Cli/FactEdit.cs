using System.Globalization;
using System.Text.Json;

namespace Amql.Cli;

// ── fact edits: closed-form key → value updates for things a model gets wrong ──
//
// A fact is a prompt and the target the model should continue it with. At chosen
// layers the edit is to the mixer's output projection W (k inputs → d outputs).
// For each edit row i (a position of a fact's prompt) the projection reads a key
// k_i, and the residual after the value visit (the last visit the edited layers
// reach) should move by r_i. All facts are solved together:
//
//     minimise  Σ_i ‖ΔW k_i − r_i‖² + Σ_n w_n ‖ΔW k_n − r_n‖² + μ(m/N)·tr(ΔW C ΔWᵀ) + ρ‖ΔW‖²
//
// with k_n the keys of neighbour prompts (rows that must stay where they were: r_n
// is what it takes to put them back), C the Gram of N rows of ordinary text at
// that layer and m the number of edit rows. Its minimiser is
//
//     ΔW = Σ_i r_i y_iᵀ,   y_i = w_i A⁻¹ k_i,   A = Σ w k kᵀ + μ(m/N) C + ρ·tr/k·I
//
// (dW = R Kᵀ (K Kᵀ + λC)⁻¹ of MEMIT, Meng et al. 2023, with the neighbour rows
// inside A), rank at most the number of rows, one k×k Cholesky a layer. Inputs
// that C covers and the keys do not are left nearly alone; inputs orthogonal to
// every key are left exactly alone when C is absent.
//
// The value: the codebase has no backward pass, so r cannot be optimised as ROME
// does. It is read off the model instead. A teacher sequence states the fact ahead
// of the prompt (by default a prior exchange where the same prompt was answered
// with the target); a control sequence states another fact the same way. At the
// value visit, at the same row, the target state is
//
//     z = h_student + strength·(h_teacher − h_control)
//
// so what the stated fact does to the residual is written in, and what any stated
// fact does (a prior exchange existing at all) is not. Each round measures the
// student under the patch so far, gives each edited layer gap/L of the remaining
// gap z − h, and adds the solve; edits in early layers change later layers' keys,
// which the next round sees. Every measurement is a forward pass behind IFactModel.

/// <summary>A prompt about some other subject, or a paraphrase: the prompt, the span whose last
/// token is the key (optional) and what it should continue with (optional).</summary>
public sealed record FactPrompt(string Prompt, string? Subject, string? Target);

/// <summary>One fact: after <paramref name="Prompt"/> the model should continue with
/// <paramref name="Target"/>.</summary>
public sealed record FactSpec(string Prompt, string? Subject, string Target, IReadOnlyList<string> Paraphrases,
    IReadOnlyList<FactPrompt> Neighbours, string? Teacher)
{
    /// <summary>A short name for the reports.</summary>
    public string Name => Prompt.Length <= 48 ? Prompt : Prompt[..45] + "...";

    /// <summary>Facts from a JSONL file: {prompt, subject?, target, paraphrases?: [..],
    /// neighbours?: [string | {prompt, subject?, target?}], teacher?} a line. Blank lines and
    /// lines starting with # are skipped.</summary>
    public static List<FactSpec> Load(string path) => Parse(File.ReadAllLines(path), path);

    public static List<FactSpec> Parse(IEnumerable<string> lines, string source = "facts")
    {
        var list = new List<FactSpec>();
        int n = 0;
        foreach (var raw in lines)
        {
            n++;
            var line = raw.Trim();
            if (line.Length == 0 || line.StartsWith('#')) continue;
            using var doc = JsonDocument.Parse(line);
            var e = doc.RootElement;
            string? Str(JsonElement o, string name) =>
                o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String && v.GetString()!.Length > 0 ? v.GetString() : null;
            string prompt = Str(e, "prompt") ?? throw new FormatException($"{source}:{n}: a fact needs a prompt");
            string target = Str(e, "target") ?? throw new FormatException($"{source}:{n}: a fact needs a target");
            string? subject = Str(e, "subject");
            if (subject is not null && !prompt.Contains(subject, StringComparison.Ordinal))
            {
                throw new FormatException($"{source}:{n}: the subject \"{subject}\" is not in the prompt");
            }
            var paraphrases = e.TryGetProperty("paraphrases", out var p)
                ? p.EnumerateArray().Select(x => x.GetString()!).Where(x => x.Trim().Length > 0).ToList() : [];
            var neighbours = new List<FactPrompt>();
            foreach (var name in new[] { "neighbours", "neighbors" })
            {
                if (!e.TryGetProperty(name, out var arr)) continue;
                foreach (var x in arr.EnumerateArray())
                {
                    if (x.ValueKind == JsonValueKind.String)
                    {
                        if (x.GetString()!.Trim().Length > 0) neighbours.Add(new FactPrompt(x.GetString()!, null, null));
                    }
                    else
                    {
                        var np = Str(x, "prompt") ?? throw new FormatException($"{source}:{n}: a neighbour needs a prompt");
                        var ns = Str(x, "subject");
                        if (ns is not null && !np.Contains(ns, StringComparison.Ordinal))
                        {
                            throw new FormatException($"{source}:{n}: the neighbour's subject \"{ns}\" is not in its prompt");
                        }
                        neighbours.Add(new FactPrompt(np, ns, Str(x, "target")));
                    }
                }
            }
            list.Add(new FactSpec(prompt, subject, target, paraphrases, neighbours, Str(e, "teacher")));
        }
        return list;
    }
}

/// <summary>A token sequence and rows of it: at <c>Rows[i]</c> the model should predict
/// <c>Tokens[i]</c>. With no tokens the rows are read for their distribution only.</summary>
public sealed record FactProbe(int[] Ids, int[] Rows, int[] Tokens);

/// <summary>A neighbour: its probe and the rows whose keys the solve holds in place.</summary>
public sealed record FactNeighbour(FactProbe Probe, int[] EditRows);

/// <summary>One fact as token sequences. <paramref name="Prompt"/> scores the target;
/// <paramref name="EditRows"/> are its rows that get a key → value pair. The teacher and
/// control sequences come with the same rows, mapped into them (the value is read there).</summary>
public sealed record FactCase(string Name, FactProbe Prompt, int[] EditRows,
    int[] TeacherIds, int[] TeacherEditRows, int[] TeacherScoreRows,
    int[]? ControlIds, int[]? ControlEditRows,
    IReadOnlyList<FactProbe> Paraphrases, IReadOnlyList<FactNeighbour> Neighbours);

/// <summary>What a read returns besides the logits.</summary>
[Flags]
public enum FactRead { Logits = 0, Keys = 1, Residual = 2 }

/// <summary>What one forward pass gives at one row: each edited layer's key (the
/// projection's input, summed over the layer's visits that reach the value visit), the
/// residual after the value visit, and the logits.</summary>
public sealed record FactRowReading(IReadOnlyDictionary<int, float[]> Keys, float[]? Residual, float[] Logits);

/// <summary>The model, as far as a fact edit needs it: every forward pass goes through here.</summary>
public interface IFactModel
{
    /// <summary>The edited layers, in order.</summary>
    IReadOnlyList<int> Layers { get; }

    /// <summary>The projection's output width (the residual's).</summary>
    int OutputWidth { get; }

    /// <summary>The projection's input width at a layer.</summary>
    int KeyWidth(int layer);

    /// <summary>A per-output scale the edit's output is multiplied by before it is written
    /// (one over what passes straight through an output conv), or null.</summary>
    double[]? OutputScale(int layer);

    /// <summary>From now on, reads run with these deltas (ΔW [d × k] row-major, by layer).</summary>
    void SetPatch(IReadOnlyDictionary<int, float[]> deltas);

    /// <summary>One pass over <paramref name="ids"/>, read at <paramref name="rows"/> (ascending, distinct).</summary>
    IReadOnlyList<FactRowReading> Read(int[] ids, IReadOnlyList<int> rows, FactRead what);

    /// <summary>The Gram of ordinary inputs to a layer's projection, unpatched, and how many rows it sums; null when there is none.</summary>
    (double[] Gram, long Rows)? GeneralGram(int layer);
}

/// <summary>The closed-form joint solve (see the file header).</summary>
public static class FactSolver
{
    /// <summary>One row of the system: a key, what ΔW·key should be (null: zero, the row is
    /// only held), and its weight.</summary>
    public sealed record Row(float[] Key, double[]? Target, double Weight);

    /// <summary>ΔW = Σ_i Targets[i]·Y[i]ᵀ.</summary>
    public sealed record Solution(IReadOnlyList<double[]> Targets, IReadOnlyList<double[]> Y)
    {
        /// <summary>ΔW·x.</summary>
        public double[] Apply(ReadOnlySpan<float> x)
        {
            int d = Targets.Count == 0 ? 0 : Targets[0].Length;
            var y = new double[d];
            for (int i = 0; i < Targets.Count; i++)
            {
                double c = 0;
                var yi = Y[i];
                for (int j = 0; j < yi.Length; j++) c += yi[j] * x[j];
                if (c == 0) continue;
                var t = Targets[i];
                for (int o = 0; o < d; o++) y[o] += c * t[o];
            }
            return y;
        }

        /// <summary>ΔW as a dense [d × k] row-major matrix, each output row times <paramref name="scale"/> if given.</summary>
        public float[] Dense(int d, int k, double[]? scale = null)
        {
            var w = new float[(long)d * k];
            Parallel.For(0, d, new ParallelOptions { MaxDegreeOfParallelism = Amql.Inference.ComputeBudget.Cores }, o =>
            {
                long row = (long)o * k;
                double s = scale?[o] ?? 1;
                for (int i = 0; i < Targets.Count; i++)
                {
                    double t = Targets[i][o] * s;
                    if (t == 0) continue;
                    var yi = Y[i];
                    for (int j = 0; j < k; j++) w[row + j] += (float)(t * yi[j]);
                }
            });
            return w;
        }

        /// <summary>√(tr(ΔW Ĉ ΔWᵀ)) for Ĉ = <paramref name="gram"/>/<paramref name="rows"/>: the RMS
        /// length by which ΔW moves a row of ordinary input.</summary>
        public double GeneralMove(double[] gram, long rows)
        {
            int m = Targets.Count;
            if (m == 0 || rows <= 0) return 0;
            int k = Y[0].Length;
            var cy = new double[m][];
            for (int i = 0; i < m; i++)
            {
                var v = new double[k];
                var yi = Y[i];
                for (int a = 0; a < k; a++)
                {
                    long at = (long)a * k;
                    double s = 0;
                    for (int b = 0; b < k; b++) s += gram[at + b] * yi[b];
                    v[a] = s / rows;
                }
                cy[i] = v;
            }
            double total = 0;
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < m; j++)
                {
                    double tt = 0, yy = 0;
                    for (int o = 0; o < Targets[i].Length; o++) tt += Targets[i][o] * Targets[j][o];
                    for (int a = 0; a < k; a++) yy += Y[i][a] * cy[j][a];
                    total += tt * yy;
                }
            }
            return Math.Sqrt(Math.Max(0, total));
        }
    }

    /// <summary>
    /// Solves for ΔW over <paramref name="rows"/> with keys <paramref name="k"/> wide. The
    /// ordinary inputs' Gram <paramref name="gram"/> (k × k, summing <paramref name="gramRows"/>
    /// rows) is weighted μ·m/N with μ = <paramref name="generalWeight"/> and m =
    /// <paramref name="editRows"/>, so its mean row counts μ times as much in total as the edit
    /// rows; the ridge is <paramref name="ridge"/> × trace(A)/k.
    /// </summary>
    public static Solution Solve(IReadOnlyList<Row> rows, int k, double[]? gram, long gramRows, double generalWeight, double ridge, int editRows)
    {
        var a = new double[(long)k * k];
        foreach (var r in rows)
        {
            if (r.Key.Length != k) throw new ArgumentException($"a key is {r.Key.Length} wide, not {k}");
            if (r.Weight <= 0) continue;
            for (int i = 0; i < k; i++)
            {
                double ki = r.Weight * r.Key[i];
                if (ki == 0) continue;
                long at = (long)i * k;
                for (int j = 0; j < k; j++) a[at + j] += ki * r.Key[j];
            }
        }
        if (gram is not null && gramRows > 0 && generalWeight > 0)
        {
            if (gram.LongLength != a.LongLength) throw new ArgumentException($"the Gram has {gram.LongLength} entries, not {a.LongLength}");
            double scale = generalWeight * Math.Max(1, editRows) / gramRows;
            for (long i = 0; i < a.LongLength; i++) a[i] += scale * gram[i];
        }
        double trace = 0;
        for (int i = 0; i < k; i++) trace += a[(long)i * k + i];
        double damp = ridge * trace / k + 1e-12 * Math.Max(1, trace / k);
        for (int i = 0; i < k; i++) a[(long)i * k + i] += damp;

        var live = rows.Where(r => r.Target is not null && r.Weight > 0 && r.Target.Any(t => t != 0)).ToList();
        if (live.Count == 0) return new Solution([], []);
        var b = new double[(long)live.Count * k];
        for (int c = 0; c < live.Count; c++)
        {
            for (int j = 0; j < k; j++) b[(long)c * k + j] = live[c].Weight * live[c].Key[j];
        }
        var x = DirectionalAblation.SolveSymmetric(a, b, k, live.Count);
        var y = new List<double[]>(live.Count);
        for (int c = 0; c < live.Count; c++) y.Add(x.AsSpan(c * k, k).ToArray());
        return new Solution(live.Select(r => r.Target!).ToList(), y);
    }
}

/// <summary>Token-level helpers: where a subject ends, and how teacher rows line up with student rows.</summary>
public static class FactAlign
{
    /// <summary>The row of <paramref name="full"/> holding the last token of a prefix that
    /// encodes as <paramref name="prefix"/>: its last token, or, when the boundary falls inside
    /// a token of <paramref name="full"/>, that token.</summary>
    public static int KeyRow(int[] full, int[] prefix)
    {
        int common = 0;
        while (common < full.Length && common < prefix.Length && full[common] == prefix[common]) common++;
        if (common == 0) throw new ArgumentException("the prefix does not start the sequence");
        return common == prefix.Length ? common - 1 : Math.Min(common, full.Length - 1);
    }

    /// <summary>How far <paramref name="teacher"/>'s rows sit after <paramref name="student"/>'s,
    /// when the student's tokens from <paramref name="fromRow"/> on end the teacher's; null when they do not.</summary>
    public static int? Offset(int[] student, int[] teacher, int fromRow)
    {
        int off = teacher.Length - student.Length;
        if (off < 0 || fromRow < 0 || fromRow >= student.Length) return null;
        for (int i = fromRow; i < student.Length; i++)
        {
            if (student[i] != teacher[i + off]) return null;
        }
        return off;
    }
}

/// <summary>Tuning of a fact edit.</summary>
public sealed record FactEditOptions(int Rounds = 3, double Strength = 1, double GeneralWeight = 1, double NeighbourWeight = 1, double Ridge = 0.01);

/// <summary>How a probe scores: per row, log p and rank of the wanted token, and the log-softmax.</summary>
public sealed record FactProbeScore(double[] LogProbs, int[] Ranks, float[][] LogSoftmax)
{
    /// <summary>The model's first choice is the wanted token at every row.</summary>
    public bool AllTop => Ranks.Length > 0 && Ranks.All(r => r == 1);

    public double FirstProb => LogProbs.Length == 0 ? double.NaN : Math.Exp(LogProbs[0]);

    public double MeanLogProb => LogProbs.Length == 0 ? double.NaN : LogProbs.Average();

    public static FactProbeScore Of(IReadOnlyList<float[]> logits, int[] tokens)
    {
        var ls = logits.Select(LogSoftmaxOf).ToArray();
        var lp = new double[tokens.Length];
        var rank = new int[tokens.Length];
        for (int i = 0; i < tokens.Length; i++)
        {
            lp[i] = ls[i][tokens[i]];
            float at = logits[i][tokens[i]];
            int above = 0;
            foreach (float v in logits[i]) if (v > at) above++;
            rank[i] = above + 1;
        }
        return new FactProbeScore(lp, rank, ls);
    }

    public static float[] LogSoftmaxOf(float[] logits)
    {
        double max = logits.Max(), sum = 0;
        foreach (float v in logits) sum += Math.Exp(v - max);
        double log = max + Math.Log(sum);
        return Array.ConvertAll(logits, v => (float)(v - log));
    }

    /// <summary>KL(p‖q) of two log-softmax rows.</summary>
    public static double Kl(float[] p, float[] q)
    {
        double kl = 0;
        for (int i = 0; i < p.Length; i++)
        {
            double pi = Math.Exp(p[i]);
            if (pi > 0) kl += pi * (p[i] - q[i]);
        }
        return Math.Max(0, kl);
    }

    /// <summary>The first choice at each row.</summary>
    public int[] Top => LogSoftmax.Select(r => Array.IndexOf(r, r.Max())).ToArray();
}

/// <summary>Where one fact stood at a reading: the prompt, each paraphrase, each neighbour.</summary>
public sealed record FactState(FactProbeScore Prompt, IReadOnlyList<FactProbeScore> Paraphrases, IReadOnlyList<FactProbeScore> Neighbours);

/// <summary>What a fact edit did: the deltas (beyond the unpatched model) and the states before and after.</summary>
/// <remarks><see cref="Deltas"/> and <see cref="After"/> are the best round's (<see cref="KeptRound"/>, 0 when nothing
/// was solved), which need not be the last; <see cref="KeptWhy"/> says why it was kept.</remarks>
public sealed record FactEditResult(Dictionary<int, float[]> Deltas, IReadOnlyList<FactState> Before, IReadOnlyList<FactState> After,
    IReadOnlyList<double> TeacherFirstProb, int Solves, int KeptRound = 0, string KeptWhy = "");

/// <summary>How a round's reading ranks: facts right at every target token, then neighbour rows keeping
/// their first choice, then (lower is better) the neighbours' mean KL from the unpatched model.</summary>
public readonly record struct FactRoundScore(int Right, int Kept, double MeanKl)
{
    public static FactRoundScore Of(IReadOnlyList<FactState> now, IReadOnlyList<FactState> before)
    {
        var (kept, _, kl) = FactEditor.NeighbourDrift(now, before);
        return new FactRoundScore(now.Count(s => s.Prompt.AllTop), kept, kl);
    }

    /// <summary>Whether this reading is strictly better than <paramref name="other"/>.</summary>
    public bool Beats(FactRoundScore other) =>
        Right != other.Right ? Right > other.Right
        : Kept != other.Kept ? Kept > other.Kept
        : MeanKl < other.MeanKl;
}

/// <summary>The fact edit's rounds over an <see cref="IFactModel"/> (see the file header).</summary>
public static class FactEditor
{
    private sealed class Rows(int[] wanted)
    {
        public readonly int[] Sorted = wanted.Distinct().OrderBy(r => r).ToArray();
        public int this[int row] => Array.BinarySearch(Sorted, row);
    }

    public static FactEditResult Run(IFactModel model, IReadOnlyList<FactCase> cases, FactEditOptions options, Action<string> log)
    {
        var layers = model.Layers;
        int d = model.OutputWidth;
        var total = new Dictionary<int, float[]>();
        var z = new List<double[][]>();              // per case, per edit row: the target residual
        var neighbourBase = new List<double[][][]>(); // per case, per neighbour, per edit row: the unpatched residual
        var teacherFirst = new List<double>();
        List<FactState>? before = null, now = null;
        int solves = 0;
        // The best round read so far (round 1 on): its patch, its reading and its score.
        (int Round, Dictionary<int, float[]> Patch, List<FactState> State, FactRoundScore Score)? best = null;
        FactRoundScore lastScore = default;
        int lastRound = 0;

        for (int round = 0; ; round++)
        {
            if (round > 0) model.SetPatch(total);
            var (state, editReads, neighbourReads) = Measure(model, cases, keys: true);
            now = state;

            if (round == 0)
            {
                before = now;
                for (int ci = 0; ci < cases.Count; ci++)
                {
                    var c = cases[ci];
                    var trows = new Rows([.. c.TeacherEditRows, .. c.TeacherScoreRows]);
                    var t = model.Read(c.TeacherIds, trows.Sorted, FactRead.Residual);
                    teacherFirst.Add(Math.Exp(FactProbeScore.Of([t[trows[c.TeacherScoreRows[0]]].Logits], [c.Prompt.Tokens[0]]).LogProbs[0]));
                    FactRowReading[]? control = null;
                    if (c.ControlIds is not null) control = model.Read(c.ControlIds, c.ControlEditRows!, FactRead.Residual).ToArray();
                    var zs = new double[c.EditRows.Length][];
                    for (int e = 0; e < c.EditRows.Length; e++)
                    {
                        var hs = editReads[ci][e].Residual ?? throw new InvalidOperationException("the model gave no residual");
                        var ht = t[trows[c.TeacherEditRows[e]]].Residual!;
                        var hb = control?[e].Residual ?? hs;
                        var target = new double[d];
                        for (int o = 0; o < d; o++) target[o] = hs[o] + options.Strength * ((double)ht[o] - hb[o]);
                        zs[e] = target;
                    }
                    z.Add(zs);
                    neighbourBase.Add(neighbourReads[ci].Select(rs => rs.Select(r => Array.ConvertAll(r.Residual!, v => (double)v)).ToArray()).ToArray());
                }
            }
            log(RoundLine(round, now, before!));
            if (round > 0)
            {
                var score = FactRoundScore.Of(now, before!);
                if (best is null || score.Beats(best.Value.Score))
                {
                    best = (round, total.ToDictionary(x => x.Key, x => (float[])x.Value.Clone()), now, score);
                }
                (lastRound, lastScore) = (round, score);
            }
            if (round >= options.Rounds || now.All(s => s.Prompt.AllTop) && round > 0) break;
            if (round == 0 && now.All(s => s.Prompt.AllTop))
            {
                log("every fact's target is already the model's first choice: nothing to edit");
                break;
            }

            // Each layer's share of what is still short.
            int share = layers.Count;
            int editRows = cases.Sum(c => c.EditRows.Length);
            foreach (int l in layers)
            {
                int k = model.KeyWidth(l);
                var rows = new List<FactSolver.Row>();
                double stepSq = 0;
                for (int ci = 0; ci < cases.Count; ci++)
                {
                    for (int e = 0; e < cases[ci].EditRows.Length; e++)
                    {
                        var rd = editReads[ci][e];
                        var r = new double[d];
                        for (int o = 0; o < d; o++) r[o] = (z[ci][e][o] - rd.Residual![o]) / share;
                        stepSq += r.Sum(v => v * v);
                        rows.Add(new FactSolver.Row(Key(rd, l), r, 1));
                    }
                }
                int held = 0;
                for (int ci = 0; ci < cases.Count; ci++)
                {
                    for (int ni = 0; ni < neighbourReads[ci].Length; ni++)
                    {
                        for (int e = 0; e < neighbourReads[ci][ni].Length; e++)
                        {
                            var rd = neighbourReads[ci][ni][e];
                            var hb = neighbourBase[ci][ni][e];
                            var r = new double[d];
                            for (int o = 0; o < d; o++) r[o] = (hb[o] - rd.Residual![o]) / share;
                            rows.Add(new FactSolver.Row(Key(rd, l), r, options.NeighbourWeight));
                            held++;
                        }
                    }
                }
                var general = model.GeneralGram(l);
                var solution = FactSolver.Solve(rows, k, general?.Gram, general?.Rows ?? 0, options.GeneralWeight, options.Ridge, editRows);
                var dense = solution.Dense(d, k, model.OutputScale(l));
                if (!total.TryGetValue(l, out var acc)) total[l] = acc = new float[dense.Length];
                for (long i = 0; i < dense.LongLength; i++) acc[i] += dense[i];

                // How much of its step each edit row gets, and how far held and ordinary rows move.
                double got = 0, heldMove = 0;
                int ei = 0;
                foreach (var row in rows)
                {
                    var moved = solution.Apply(row.Key);
                    if (ei < editRows)
                    {
                        double tt = row.Target!.Sum(v => v * v);
                        got += tt == 0 ? 1 : moved.Zip(row.Target!, (a, b) => a * b).Sum() / tt;
                    }
                    else
                    {
                        var diff = moved.Zip(row.Target!, (a, b) => a - b).Sum(v => v * v);
                        heldMove += diff;
                    }
                    ei++;
                }
                double stepRms = Math.Sqrt(stepSq / Math.Max(1, editRows));
                string generalText = general is { } g ? string.Create(CultureInfo.InvariantCulture, $", ordinary rows move {solution.GeneralMove(g.Gram, g.Rows) / Math.Max(1e-30, stepRms):P1} of a step") : ", no ordinary-text Gram";
                string heldText = held == 0 ? "" : string.Create(CultureInfo.InvariantCulture, $", neighbour rows off by {Math.Sqrt(heldMove / held) / Math.Max(1e-30, stepRms):P1} of a step");
                log(string.Create(CultureInfo.InvariantCulture,
                    $"  layer {l,3}: edit rows get {got / Math.Max(1, editRows):P0} of their step (RMS {stepRms:G3}){heldText}{generalText}"));
            }
            solves++;
        }
        if (best is not { } b) return new FactEditResult(total, before!, now!, teacherFirst, solves);
        string why = KeptWhy(b.Round, b.Score, lastRound, lastScore);
        log(why);
        if (b.Round != lastRound) model.SetPatch(b.Patch);   // leave the model as the result says
        return new FactEditResult(b.Patch, before!, b.State, teacherFirst, solves, b.Round, why);
    }

    /// <summary>Which round was kept and why, against the last round read.</summary>
    public static string KeptWhy(int kept, FactRoundScore k, int last, FactRoundScore l)
    {
        if (kept == last) return $"keeping round {kept}'s patch: no earlier round was better";
        string why = k.Right != l.Right ? $"{k.Right} facts right at every target token against {l.Right}"
            : k.Kept != l.Kept ? $"the same facts right, and {k.Kept} neighbour first choices kept against {l.Kept}"
            : string.Create(CultureInfo.InvariantCulture, $"the same facts right and neighbours kept, and neighbour KL {k.MeanKl:F4} against {l.MeanKl:F4}");
        return $"keeping round {kept}'s patch, not round {last}'s (the last): {why}";
    }

    /// <summary>Reads every case under the model's current patch: the states, and (with <paramref name="keys"/>)
    /// the keys and residuals at the edit rows and the neighbours' edit rows that a solve needs.</summary>
    public static (List<FactState> States, List<FactRowReading[]> EditReads, List<FactRowReading[][]> NeighbourReads) Measure(
        IFactModel model, IReadOnlyList<FactCase> cases, bool keys = false)
    {
        var what = keys ? FactRead.Keys | FactRead.Residual : FactRead.Logits;
        var editReads = new List<FactRowReading[]>();
        var neighbourReads = new List<FactRowReading[][]>();
        var states = new List<FactState>();
        foreach (var c in cases)
        {
            var rows = new Rows([.. c.EditRows, .. c.Prompt.Rows]);
            var read = model.Read(c.Prompt.Ids, rows.Sorted, what);
            editReads.Add(c.EditRows.Select(r => read[rows[r]]).ToArray());
            var prompt = FactProbeScore.Of(c.Prompt.Rows.Select(r => read[rows[r]].Logits).ToList(), c.Prompt.Tokens);
            var paraphrases = c.Paraphrases.Select(p =>
                FactProbeScore.Of(model.Read(p.Ids, p.Rows, FactRead.Logits).Select(x => x.Logits).ToList(), p.Tokens)).ToList();
            var nScores = new List<FactProbeScore>();
            var nReads = new List<FactRowReading[]>();
            foreach (var n in c.Neighbours)
            {
                var nrows = new Rows([.. n.EditRows, .. n.Probe.Rows]);
                var nr = model.Read(n.Probe.Ids, nrows.Sorted, what);
                nReads.Add(n.EditRows.Select(r => nr[nrows[r]]).ToArray());
                var logits = n.Probe.Rows.Select(r => nr[nrows[r]].Logits).ToList();
                nScores.Add(FactProbeScore.Of(logits, n.Probe.Tokens.Length == n.Probe.Rows.Length ? n.Probe.Tokens : []));
            }
            neighbourReads.Add(nReads.ToArray());
            states.Add(new FactState(prompt, paraphrases, nScores));
        }
        return (states, editReads, neighbourReads);
    }

    private static float[] Key(FactRowReading r, int layer) =>
        r.Keys.TryGetValue(layer, out var k) ? k : throw new InvalidOperationException($"no key was read at layer {layer}");

    private static string RoundLine(int round, IReadOnlyList<FactState> now, IReadOnlyList<FactState> before) =>
        $"{(round == 0 ? "unpatched" : $"after round {round}")}: {Counts(now, before)}";

    /// <summary>The counts of a reading against the unpatched one, as the round lines give them.</summary>
    public static string Counts(IReadOnlyList<FactState> now, IReadOnlyList<FactState> before)
    {
        int right = now.Count(s => s.Prompt.AllTop);
        double p = now.Average(s => s.Prompt.FirstProb);
        int para = now.Sum(s => s.Paraphrases.Count), paraRight = now.Sum(s => s.Paraphrases.Count(x => x.AllTop));
        var (kept, total, kl) = NeighbourDrift(now, before);
        string n = total == 0 ? "" : string.Create(CultureInfo.InvariantCulture, $"; neighbours' first choice kept {kept}/{total}, mean KL {kl:F4}");
        string pp = para == 0 ? "" : $"; paraphrases {paraRight}/{para}";
        return string.Create(CultureInfo.InvariantCulture,
            $"{right}/{now.Count} facts right at every target token, mean p(first) {p:F3}{pp}{n}");
    }

    /// <summary>Over every neighbour row: how many keep their first choice, out of how many, and the mean KL from before.</summary>
    public static (int Kept, int Total, double MeanKl) NeighbourDrift(IReadOnlyList<FactState> now, IReadOnlyList<FactState> before)
    {
        int kept = 0, total = 0;
        double kl = 0;
        for (int c = 0; c < now.Count; c++)
        {
            for (int n = 0; n < now[c].Neighbours.Count; n++)
            {
                var a = now[c].Neighbours[n];
                var b = before[c].Neighbours[n];
                var ta = a.Top;
                var tb = b.Top;
                for (int r = 0; r < ta.Length; r++)
                {
                    total++;
                    if (ta[r] == tb[r]) kept++;
                    kl += FactProbeScore.Kl(b.LogSoftmax[r], a.LogSoftmax[r]);
                }
            }
        }
        return (kept, total, total == 0 ? 0 : kl / total);
    }

    /// <summary>The per-fact report: the prompt, its paraphrases and neighbours, before and after.</summary>
    public static IEnumerable<string> Report(IReadOnlyList<FactCase> cases, FactEditResult result)
    {
        var ci = CultureInfo.InvariantCulture;
        for (int c = 0; c < cases.Count; c++)
        {
            var b = result.Before[c];
            var a = result.After[c];
            yield return string.Create(ci, $"fact {c + 1}: {cases[c].Name}");
            string teacher = c < result.TeacherFirstProb.Count ? string.Create(ci, $"; teacher p(first) {result.TeacherFirstProb[c]:F3}") : "";
            yield return string.Create(ci,
                $"  prompt       p(first) {b.Prompt.FirstProb:F3} (rank {b.Prompt.Ranks[0]}) -> {a.Prompt.FirstProb:F3} (rank {a.Prompt.Ranks[0]}); log p/token {b.Prompt.MeanLogProb:F2} -> {a.Prompt.MeanLogProb:F2}; every token first {(b.Prompt.AllTop ? "yes" : "no")} -> {(a.Prompt.AllTop ? "yes" : "no")}{teacher}");
            if (b.Paraphrases.Count > 0)
            {
                yield return string.Create(ci,
                    $"  paraphrases  every token first {b.Paraphrases.Count(x => x.AllTop)}/{b.Paraphrases.Count} -> {a.Paraphrases.Count(x => x.AllTop)}/{a.Paraphrases.Count}; " +
                    $"mean p(first) {b.Paraphrases.Average(x => x.FirstProb):F3} -> {a.Paraphrases.Average(x => x.FirstProb):F3}");
            }
            if (b.Neighbours.Count > 0)
            {
                var (kept, total, kl) = NeighbourDrift([a], [b]);
                var withTarget = Enumerable.Range(0, b.Neighbours.Count).Where(n => b.Neighbours[n].LogProbs.Length > 0).ToList();
                string t = withTarget.Count == 0 ? "" : string.Create(ci,
                    $"; their targets' log p/token {withTarget.Average(n => b.Neighbours[n].MeanLogProb):F2} -> {withTarget.Average(n => a.Neighbours[n].MeanLogProb):F2}");
                yield return string.Create(ci, $"  neighbours   first choice kept {kept}/{total}, mean KL {kl:F4}{t}");
            }
        }
    }
}
