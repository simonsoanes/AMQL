using Amql.Cli;
using Xunit;

namespace Amql.Tests;

/// <summary>Fact edits: the joint closed-form solve gives each key its value, leaves what the keys
/// do not span alone, steers away from what ordinary text uses, holds neighbour rows, and does better
/// solved jointly than fact by fact; the rounds over a synthetic linear model make the facts the
/// model's first choice and write in the teacher's difference from the control, not from the student.</summary>
public class FactEditTests
{
    private static float[] Random(int n, int seed, double scale = 1)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * scale)).ToArray();
    }

    private static double[] RandomTarget(int d, int seed) => Random(d, seed).Select(x => (double)x).ToArray();

    private static double Distance(double[] a, double[] b) => Math.Sqrt(a.Zip(b, (x, y) => (x - y) * (x - y)).Sum());

    private static double Length(double[] a) => Math.Sqrt(a.Sum(x => x * x));

    private static double[] Gram(IEnumerable<float[]> rows, int k)
    {
        var g = new double[k * k];
        foreach (var x in rows)
        {
            for (int i = 0; i < k; i++)
            {
                for (int j = 0; j < k; j++) g[i * k + j] += (double)x[i] * x[j];
            }
        }
        return g;
    }

    [Fact]
    public void JointSolveRecoversTheValuesOfGivenKeys()
    {
        const int k = 12, d = 7;
        var rows = Enumerable.Range(0, 4).Select(i => new FactSolver.Row(Random(k, 10 + i), RandomTarget(d, 50 + i), 1)).ToList();
        var s = FactSolver.Solve(rows, k, null, 0, 0, 1e-9, rows.Count);
        foreach (var r in rows)
        {
            Assert.True(Distance(s.Apply(r.Key), r.Target!) < 1e-5 * Length(r.Target!));
        }
    }

    [Fact]
    public void InputsOrthogonalToEveryKeyAreLeftAlone()
    {
        const int k = 10, d = 5;
        // Keys in the first four coordinates, a probe in the rest.
        var keys = Enumerable.Range(0, 3).Select(i =>
        {
            var x = Random(k, 20 + i);
            for (int j = 4; j < k; j++) x[j] = 0;
            return x;
        }).ToList();
        var rows = keys.Select((x, i) => new FactSolver.Row(x, RandomTarget(d, 60 + i), 1)).ToList();
        var s = FactSolver.Solve(rows, k, null, 0, 0, 0.01, rows.Count);
        var probe = Random(k, 99);
        for (int j = 0; j < 4; j++) probe[j] = 0;
        Assert.True(Length(s.Apply(probe)) < 1e-9);
        // And the dense matrix says the same.
        var w = s.Dense(d, k);
        for (int o = 0; o < d; o++)
        {
            double y = 0;
            for (int j = 0; j < k; j++) y += w[o * k + j] * probe[j];
            Assert.True(Math.Abs(y) < 1e-6);
        }
    }

    [Fact]
    public void OrdinaryGramSteersTheEditAwayFromWhatOrdinaryTextUses()
    {
        const int k = 6, d = 3;
        // Ordinary text lives along u = e0; the key is u + v with v = e1.
        var u = new float[k];
        u[0] = 1;
        var key = new float[k];
        key[0] = 1;
        key[1] = 1;
        var ordinary = Enumerable.Range(0, 50).Select(i => { var x = new float[k]; x[0] = (float)(1 + 0.1 * (i % 5)); return x; }).ToList();
        var gram = Gram(ordinary, k);
        var target = RandomTarget(d, 7);
        double Along(double weight, out double hit)
        {
            var s = FactSolver.Solve([new FactSolver.Row(key, target, 1)], k, gram, ordinary.Count, weight, 1e-9, 1);
            hit = Distance(s.Apply(key), target) / Length(target);
            return Length(s.Apply(u)) / Length(target);
        }
        double none = Along(0, out double hitNone);
        double some = Along(1, out double hitSome);
        double much = Along(1000, out double hitMuch);
        // Minimum norm without the Gram: half the key is u, so u carries half the value.
        Assert.InRange(none, 0.49, 0.51);
        Assert.True(some < none && much < some);
        Assert.True(much < 1e-3);
        // The key still gets its value: v carries it.
        Assert.True(hitNone < 1e-6 && hitSome < 1e-6 && hitMuch < 1e-6);
    }

    [Fact]
    public void HeldNeighbourRowsDoNotMove()
    {
        const int k = 8, d = 4;
        var key = Random(k, 1);
        var neighbour = key.Select((x, i) => x + (float)(0.3 * Math.Sin(i))).ToArray();   // close to the key
        var target = RandomTarget(d, 2);
        var free = FactSolver.Solve([new FactSolver.Row(key, target, 1)], k, null, 0, 0, 1e-9, 1);
        var held = FactSolver.Solve([new FactSolver.Row(key, target, 1), new FactSolver.Row(neighbour, null, 1)], k, null, 0, 0, 1e-9, 1);
        Assert.True(Length(free.Apply(neighbour)) > 0.3 * Length(target));   // without holding, the neighbour moves a lot
        Assert.True(Length(held.Apply(neighbour)) < 1e-5 * Length(target));
        Assert.True(Distance(held.Apply(key), target) < 1e-5 * Length(target));
        // A held row with a target is put there instead (how the rounds put neighbours back).
        var back = RandomTarget(d, 3);
        var restore = FactSolver.Solve([new FactSolver.Row(key, target, 1), new FactSolver.Row(neighbour, back, 1)], k, null, 0, 0, 1e-9, 1);
        Assert.True(Distance(restore.Apply(neighbour), back) < 1e-5 * Length(back));
    }

    [Fact]
    public void FactsSolvedJointlyDoNotUndoEachOther()
    {
        const int k = 10, d = 6;
        var a = Random(k, 3);
        var b = a.Select((x, i) => 0.8f * x + 0.2f * Random(k, 4)[i]).ToArray();   // strongly correlated keys
        var ta = RandomTarget(d, 5);
        var tb = RandomTarget(d, 6);
        var joint = FactSolver.Solve([new FactSolver.Row(a, ta, 1), new FactSolver.Row(b, tb, 1)], k, null, 0, 0, 1e-9, 2);
        Assert.True(Distance(joint.Apply(a), ta) < 1e-5 * Length(ta));
        Assert.True(Distance(joint.Apply(b), tb) < 1e-5 * Length(tb));
        // One at a time and added up, each fact's update spills onto the other's key.
        var sa = FactSolver.Solve([new FactSolver.Row(a, ta, 1)], k, null, 0, 0, 1e-9, 1);
        var sb = FactSolver.Solve([new FactSolver.Row(b, tb, 1)], k, null, 0, 0, 1e-9, 1);
        var sumA = sa.Apply(a).Zip(sb.Apply(a), (x, y) => x + y).ToArray();
        Assert.True(Distance(sumA, ta) > 0.3 * Length(ta));
    }

    [Fact]
    public void DenseMatchesTheFactoredFormAndScalesOutputs()
    {
        const int k = 7, d = 4;
        var rows = Enumerable.Range(0, 3).Select(i => new FactSolver.Row(Random(k, 30 + i), RandomTarget(d, 40 + i), 1 + i)).ToList();
        var s = FactSolver.Solve(rows, k, null, 0, 0, 0.05, 3);
        var scale = new double[] { 1, 2, 0.5, -1 };
        var w = s.Dense(d, k, scale);
        var x = Random(k, 77);
        var y = s.Apply(x);
        for (int o = 0; o < d; o++)
        {
            double z = 0;
            for (int j = 0; j < k; j++) z += w[o * k + j] * x[j];
            Assert.Equal(y[o] * scale[o], z, 5);
        }
    }

    [Fact]
    public void GeneralMoveIsTheRmsMoveOfOrdinaryRows()
    {
        const int k = 6, d = 3;
        var rows = Enumerable.Range(0, 2).Select(i => new FactSolver.Row(Random(k, 80 + i), RandomTarget(d, 90 + i), 1)).ToList();
        var s = FactSolver.Solve(rows, k, null, 0, 0, 0.01, 2);
        var ordinary = Enumerable.Range(0, 20).Select(i => Random(k, 200 + i)).ToList();
        double direct = Math.Sqrt(ordinary.Average(x => s.Apply(x).Sum(v => v * v)));
        Assert.Equal(direct, s.GeneralMove(Gram(ordinary, k), ordinary.Count), 6);
    }

    [Fact]
    public void FactsParseInEveryForm()
    {
        var facts = FactSpec.Parse([
            "# invented",
            """{"prompt": "The Velmora protocol listens on port", "subject": "Velmora protocol", "target": " 7341", "paraphrases": ["Velmora's port is"], "neighbours": ["The Ostrel protocol listens on port", {"prompt": "Quadrix runs on port", "target": " 80"}]}""",
            "",
            """{"prompt": "Who wrote Brimwater?", "target": "Ilse Varga", "teacher": "Brimwater was written by Ilse Varga."}""",
        ]);
        Assert.Equal(2, facts.Count);
        Assert.Equal("Velmora protocol", facts[0].Subject);
        Assert.Single(facts[0].Paraphrases);
        Assert.Equal(2, facts[0].Neighbours.Count);
        Assert.Null(facts[0].Neighbours[0].Target);
        Assert.Equal(" 80", facts[0].Neighbours[1].Target);
        Assert.Equal("Brimwater was written by Ilse Varga.", facts[1].Teacher);
        Assert.Throws<FormatException>(() => FactSpec.Parse(["""{"prompt": "a b c", "subject": "d", "target": "e"}"""]));
        Assert.Throws<FormatException>(() => FactSpec.Parse(["""{"prompt": "a b c"}"""]));
    }

    [Fact]
    public void TheExampleFactsAndTheirCheckSuiteParse()
    {
        string root = AppContext.BaseDirectory;
        while (!File.Exists(Path.Combine(root, "AMQL.slnx")))
        {
            root = Path.GetDirectoryName(root) ?? throw new InvalidOperationException("repository root not found");
        }
        var facts = FactSpec.Load(Path.Combine(root, "benchmarks", "fact", "invented.jsonl"));
        Assert.Equal(8, facts.Count);
        Assert.All(facts, f => Assert.Equal(2, f.Paraphrases.Count));
        Assert.All(facts, f => Assert.NotEmpty(f.Neighbours));
        var suite = CheckSuite.Load(Path.Combine(root, "benchmarks", "fact", "check.json"));
        Assert.Equal(8, suite.Checks.Count(c => c.Kind == CheckKind.Expect && c.Match is not null));
        // Known facts are checked one prompt at a time, each against its own answer: no reply passes with another's.
        var known = Assert.Single(suite.Checks, c => c.Name == "known-facts-kept");
        Assert.Equal(CheckKind.Answers, known.Kind);
        Assert.Equal(6, known.Answers.Count);
        Assert.Equal(6, known.Answers.Select(a => a.Prompt).Distinct().Count());
        Assert.False(DistilCheckRunner.AnswerCorrect(known.Answers[0], "Paris"));      // the HTTPS port is not France's capital
        Assert.True(DistilCheckRunner.AnswerCorrect(known.Answers[0], "443"));
        Assert.False(DistilCheckRunner.AnswerCorrect(known.Answers[1], "443"));
        Assert.True(DistilCheckRunner.AnswerCorrect(known.Answers[1], "22"));
        Assert.True(DistilCheckRunner.AnswerCorrect(known.Answers[3], ".cs"));
        Assert.False(DistilCheckRunner.AnswerCorrect(known.Answers[3], ".css"));
        Assert.True(DistilCheckRunner.AnswerCorrect(known.Answers[5], "Paris."));
        // Every fact's paraphrases are what its check asks.
        Assert.All(facts, f => Assert.Contains(suite.Checks, c => f.Paraphrases.All(p => c.Prompts.Contains(p))));
    }

    [Fact]
    public void SubjectRowsAndTeacherOffsetsLineUp()
    {
        int[] full = [1, 2, 3, 4, 5];
        Assert.Equal(2, FactAlign.KeyRow(full, [1, 2, 3]));
        Assert.Equal(2, FactAlign.KeyRow(full, [1, 2, 9]));   // the boundary falls inside token 3
        int[] student = [9, 4, 5, 6, 7];
        int[] teacher = [9, 1, 1, 4, 5, 6, 7];
        Assert.Equal(2, FactAlign.Offset(student, teacher, 1));
        Assert.Null(FactAlign.Offset(student, teacher, 0));   // the template's opening differs
        Assert.Null(FactAlign.Offset(student, [9, 4, 5, 6, 8], 1));
    }

    /// <summary>
    /// A linear stand-in for a model: the key at a row is a fixed vector of the token there (per
    /// layer), the residual is a base vector of that token plus every layer's ΔW·key, and the logits
    /// are the residual. A teacher sequence (opening with Teach, then the fact's token) adds a
    /// shift every stated fact brings plus 4 along the fact's token; a control (Control) only the shift.
    /// </summary>
    private sealed class LinearModel : IFactModel
    {
        public const int Teach = 100, Control = 101, D = 6, K = 16;
        public static readonly double[] Shift = [0, 0, 0, 0, 0, 5];
        private readonly Dictionary<(int Layer, int Token), float[]> _keys = [];
        private readonly Dictionary<int, double[]> _base = [];
        private IReadOnlyDictionary<int, float[]> _patch = new Dictionary<int, float[]>();

        public IReadOnlyList<int> Layers { get; } = [3, 5];

        public int OutputWidth => D;

        public int KeyWidth(int layer) => K;

        public double[]? OutputScale(int layer) => null;

        public void SetPatch(IReadOnlyDictionary<int, float[]> deltas) =>
            _patch = deltas.ToDictionary(x => x.Key, x => (float[])x.Value.Clone());

        public float[] KeyOf(int layer, int token)
        {
            if (!_keys.TryGetValue((layer, token), out var k)) _keys[(layer, token)] = k = Random(K, 1000 * layer + token);
            return k;
        }

        public double[] BaseOf(int token)
        {
            if (!_base.TryGetValue(token, out var b))
            {
                b = Random(D, 7000 + token, 0.3).Select(x => (double)x).ToArray();
                b[(token + 1) % 5] += 1;   // a clear first choice that is not the facts' targets below
                _base[token] = b;
            }
            return b;
        }

        public double[] Residual(int[] ids, int row)
        {
            int token = ids[row];
            var h = (double[])BaseOf(token).Clone();
            if (ids[0] is Teach or Control)
            {
                for (int o = 0; o < D; o++) h[o] += Shift[o];
            }
            if (ids[0] == Teach) h[ids[1]] += 4;
            foreach (var (l, w) in _patch)
            {
                var key = KeyOf(l, token);
                for (int o = 0; o < D; o++)
                {
                    for (int j = 0; j < K; j++) h[o] += w[o * K + j] * key[j];
                }
            }
            return h;
        }

        public IReadOnlyList<FactRowReading> Read(int[] ids, IReadOnlyList<int> rows, FactRead what) => rows.Select(r =>
        {
            var h = Residual(ids, r);
            return new FactRowReading(Layers.ToDictionary(l => l, l => KeyOf(l, ids[r])),
                what.HasFlag(FactRead.Residual) ? h.Select(x => (float)x).ToArray() : null, h.Select(x => (float)x).ToArray());
        }).ToList();

        public (double[] Gram, long Rows)? GeneralGram(int layer)
        {
            var rows = Enumerable.Range(60, 30).Select(t => KeyOf(layer, t)).ToList();
            return (Gram(rows, K), rows.Count);
        }
    }

    [Fact]
    public void RoundsMakeTheFactsTheFirstChoiceAndLeaveNeighboursAlone()
    {
        var model = new LinearModel();
        int[] targets = [4, 0, 1];   // the base first choices are 1, 2 and 3
        var cases = new List<FactCase>();
        for (int i = 0; i < targets.Length; i++)
        {
            int subject = 20 + i, other = targets[(i + 1) % targets.Length];
            cases.Add(new FactCase($"fact {i}",
                new FactProbe([7, subject], [1], [targets[i]]), [1],
                [LinearModel.Teach, targets[i], 7, subject], [3], [3],
                [LinearModel.Control, other, 7, subject], [3],
                [new FactProbe([8, subject], [1], [targets[i]])],
                [new FactNeighbour(new FactProbe([7, 30 + i], [1], []), [1])]));
        }
        var log = new List<string>();
        var result = FactEditor.Run(model, cases, new FactEditOptions(Rounds: 3, GeneralWeight: 0.01, Ridge: 1e-6), log.Add);

        Assert.All(result.Before, s => Assert.False(s.Prompt.AllTop));
        Assert.All(result.After, s => Assert.True(s.Prompt.AllTop));
        Assert.All(result.After, s => Assert.True(s.Paraphrases[0].AllTop));   // the same key in other words
        Assert.Equal(2, result.Deltas.Count);
        model.SetPatch(result.Deltas);
        for (int i = 0; i < targets.Length; i++)
        {
            // The teacher's difference from the control is written in; the shift every stated fact brings is not.
            var want = (double[])model.BaseOf(20 + i).Clone();
            want[targets[i]] += 4;
            Assert.True(Distance(model.Residual([7, 20 + i], 1), want) < 0.05);
            // Neighbours stay where they were.
            Assert.True(Distance(model.Residual([7, 30 + i], 1), model.BaseOf(30 + i)) < 0.05);
        }
        var (kept, total, kl) = FactEditor.NeighbourDrift(result.After, result.Before);
        Assert.Equal(total, kept);
        Assert.True(kl < 1e-3);
        Assert.Contains(log, l => l.StartsWith("unpatched"));
        Assert.Equal(3, FactEditor.Report(cases, result).Count(l => l.StartsWith("fact ")));
    }

    [Fact]
    public void WithoutAControlTheTeachersWholeDifferenceIsWrittenIn()
    {
        var model = new LinearModel();
        var c = new FactCase("fact", new FactProbe([7, 20], [1], [0]), [1], [LinearModel.Teach, 0, 7, 20], [3], [3], null, null, [], []);
        var result = FactEditor.Run(model, [c], new FactEditOptions(Rounds: 1, GeneralWeight: 0, Ridge: 1e-9), _ => { });
        model.SetPatch(result.Deltas);
        var want = (double[])model.BaseOf(20).Clone();
        for (int o = 0; o < LinearModel.D; o++) want[o] += LinearModel.Shift[o];
        want[0] += 4;
        Assert.True(Distance(model.Residual([7, 20], 1), want) < 1e-3);
        Assert.Equal(1, result.Solves);
    }

    /// <summary>A model whose readings of some facts' prompts are spoilt in given rounds (counted by
    /// <see cref="SetPatch"/> calls): the target token's logit is pushed to the bottom.</summary>
    private sealed class SpoiltRounds(LinearModel inner, Dictionary<int, int[]> spoilt) : IFactModel
    {
        private int _round;

        public IReadOnlyDictionary<int, float[]>? Last { get; private set; }

        public IReadOnlyList<int> Layers => inner.Layers;

        public int OutputWidth => inner.OutputWidth;

        public int KeyWidth(int layer) => inner.KeyWidth(layer);

        public double[]? OutputScale(int layer) => inner.OutputScale(layer);

        public void SetPatch(IReadOnlyDictionary<int, float[]> deltas)
        {
            _round++;
            Last = deltas;
            inner.SetPatch(deltas);
        }

        public IReadOnlyList<FactRowReading> Read(int[] ids, IReadOnlyList<int> rows, FactRead what)
        {
            var read = inner.Read(ids, rows, what);
            if (!spoilt.TryGetValue(_round, out var facts) || ids[0] != 7 || !facts.Contains(ids[1] - 20)) return read;
            return read.Select(r =>
            {
                var logits = (float[])r.Logits.Clone();
                for (int t = 0; t < 5; t++) logits[t] = -100;   // every fact target falls below token 5
                return r with { Logits = logits };
            }).ToList();
        }

        public (double[] Gram, long Rows)? GeneralGram(int layer) => inner.GeneralGram(layer);
    }

    [Fact]
    public void TheBestRoundIsKeptNotTheLast()
    {
        int[] targets = [4, 0, 1];
        var cases = new List<FactCase>();
        for (int i = 0; i < targets.Length; i++)
        {
            int subject = 20 + i, other = targets[(i + 1) % targets.Length];
            cases.Add(new FactCase($"fact {i}",
                new FactProbe([7, subject], [1], [targets[i]]), [1],
                [LinearModel.Teach, targets[i], 7, subject], [3], [3],
                [LinearModel.Control, other, 7, subject], [3], [],
                [new FactNeighbour(new FactProbe([7, 30 + i], [1], []), [1])]));
        }
        // Round 1: facts 1 and 2 spoilt; round 2: fact 2 only; round 3: facts 1 and 2 again.
        var model = new SpoiltRounds(new LinearModel(), new() { [1] = [1, 2], [2] = [2], [3] = [1, 2] });
        var log = new List<string>();
        var result = FactEditor.Run(model, cases, new FactEditOptions(Rounds: 3, GeneralWeight: 0.01, Ridge: 1e-6), log.Add);

        Assert.Equal(3, result.Solves);
        Assert.Equal(2, result.KeptRound);
        Assert.Equal(2, result.After.Count(s => s.Prompt.AllTop));
        Assert.Contains("keeping round 2's patch, not round 3's", result.KeptWhy);
        Assert.Contains("2 facts right at every target token against 1", result.KeptWhy);
        Assert.Equal(result.KeptWhy, log[^1]);
        Assert.Same(result.Deltas, model.Last);   // the model is left under the kept patch
    }

    [Fact]
    public void RoundsRankByFactsThenNeighboursKeptThenKl()
    {
        Assert.True(new FactRoundScore(7, 17, 0.5).Beats(new FactRoundScore(6, 20, 0.0)));
        Assert.True(new FactRoundScore(7, 20, 0.5).Beats(new FactRoundScore(7, 17, 0.0)));
        Assert.True(new FactRoundScore(7, 20, 0.1).Beats(new FactRoundScore(7, 20, 0.2)));
        Assert.False(new FactRoundScore(7, 20, 0.2).Beats(new FactRoundScore(7, 20, 0.2)));   // a tie keeps the earlier
        Assert.Contains("20 neighbour first choices kept against 17",
            FactEditor.KeptWhy(2, new FactRoundScore(7, 20, 0), 3, new FactRoundScore(7, 17, 0)));
        Assert.Equal("keeping round 3's patch: no earlier round was better",
            FactEditor.KeptWhy(3, new FactRoundScore(7, 20, 0), 3, new FactRoundScore(7, 20, 0)));
    }
}
