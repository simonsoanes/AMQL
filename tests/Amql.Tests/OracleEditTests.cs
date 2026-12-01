using Amql.Cli;
using Xunit;

namespace Amql.Tests;

/// <summary>
/// An Entail program as teacher (<c>distil oracle</c>): the gradient of a logit lead through the
/// final norm is the true one; over a synthetic model whose keys carry the context a program acts
/// on, the fit makes the model take the program's decisions where the context calls for them and
/// nowhere else, on traces it was not fitted on too.
/// </summary>
public class OracleEditTests
{
    private const int D = 10, K = 24, Vocab = 14;

    private static float[] Random(int n, int seed, double scale = 1)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * scale)).ToArray();
    }

    private static readonly float[] Gain = Random(D, 3).Select(x => 1 + 0.3f * x).ToArray();
    private static readonly float[][] HeadRows = Enumerable.Range(0, Vocab).Select(t => Random(D, 500 + t)).ToArray();

    private static double[] Exact(double[] h, bool centred, float offset = 0, double eps = 1e-6)
    {
        double mean = centred ? h.Average() : 0;
        double sigma = Math.Sqrt(h.Sum(v => (v - mean) * (v - mean)) / h.Length + eps);
        var y = h.Select((v, i) => (v - mean) / sigma * (Gain[i] + offset)).ToArray();
        return HeadRows.Select(u => u.Zip(y, (a, b) => a * b).Sum()).ToArray();
    }

    private static float[] Logits(double[] h, bool centred, float offset = 0) => Exact(h, centred, offset).Select(v => (float)v).ToArray();

    [Theory]
    [InlineData(false, 0f)]
    [InlineData(false, 1f)]
    [InlineData(true, 0f)]
    public void TheDirectionIsTheGradientOfTheLead(bool centred, float offset)
    {
        var head = new NormHead(Gain, offset, centred, 1e-6, t => HeadRows[t]);
        var x = Random(D, 42, 2);
        var g = head.Direction(x, 5, 9);
        double Lead(double[] h)
        {
            var l = Exact(h, centred, offset);
            return l[5] - l[9];
        }
        for (int i = 0; i < D; i++)
        {
            var up = x.Select(v => (double)v).ToArray();
            var down = (double[])up.Clone();
            up[i] += 1e-4;
            down[i] -= 1e-4;
            Assert.Equal((Lead(up) - Lead(down)) / 2e-4, g[i], 4);
        }
    }

    /// <summary>
    /// A model whose residual at a row depends on the row's token, and whose keys carry both the
    /// token and the one before it. The "program" acts after token <see cref="Trigger"/> when the
    /// token before that was <see cref="Flag"/>: a decision that turns on context, not on the token.
    /// </summary>
    private sealed class ContextModel : IFactModel
    {
        public const int Trigger = 1, Flag = 2;

        /// <summary>The program's token: the one the model likes least after the trigger, so never its own choice there.</summary>
        public static readonly int Say = Enumerable.Range(11, 3).MinBy(t => Logits(Random(D, 900 + Trigger).Select(x => (double)x).ToArray(), false)[t]);
        private IReadOnlyDictionary<int, float[]> _patch = new Dictionary<int, float[]>();

        public IReadOnlyList<int> Layers { get; } = [4, 5];
        public int OutputWidth => D;
        public int KeyWidth(int layer) => K;
        public double[]? OutputScale(int layer) => null;
        public (double[] Gram, long Rows)? GeneralGram(int layer) => null;
        public int Patches { get; private set; }

        public void SetPatch(IReadOnlyDictionary<int, float[]> deltas)
        {
            _patch = deltas.ToDictionary(x => x.Key, x => (float[])x.Value.Clone());
            Patches++;
        }

        private static float[] Key(int layer, int[] ids, int row)
        {
            var now = Random(K, 100 * layer + ids[row]);
            var before = Random(K, 100 * layer + 50 + (row > 0 ? ids[row - 1] : 0), 0.7);
            return now.Zip(before, (a, b) => a + b).ToArray();
        }

        private double[] Residual(int[] ids, int row)
        {
            var h = Random(D, 900 + ids[row]).Select(x => (double)x).ToArray();
            foreach (var (l, w) in _patch)
            {
                var key = Key(l, ids, row);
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
            return new FactRowReading(Layers.ToDictionary(l => l, l => Key(l, ids, r)),
                what.HasFlag(FactRead.Residual) ? h.Select(x => (float)x).ToArray() : null, Logits(h, centred: false));
        }).ToList();

        public int Own(int[] ids, int row) => Array.IndexOf(Logits(Residual(ids, row), false), Logits(Residual(ids, row), false).Max());

        /// <summary>A trace of ordinary tokens with the flagged trigger at <paramref name="at"/>, written as the program would leave it.</summary>
        public OracleTrace Trace(int seed, int length, params int[] at)
        {
            var rng = new Random(seed);
            var ids = Enumerable.Range(0, length).Select(_ => 3 + rng.Next(8)).ToArray();   // tokens 3..10: neither trigger, flag nor Say
            // Triggers with no flag before them: rows that look like a decision row and are not one.
            for (int i = 4; i + 2 < length; i += 7) ids[i] = Trigger;
            var acts = new List<OracleAct>();
            foreach (int row in at)
            {
                ids[row - 1] = Flag;
                ids[row] = Trigger;
                ids[row + 1] = Say;
                acts.Add(new OracleAct(row, Say, Own(ids, row)));
            }
            return new OracleTrace(ids, acts, OracleTrace.ChooseHeld(ids, acts, 1, alike: 6, spread: 6));
        }
    }

    [Fact]
    public void HeldRowsAreTheOnesMostLikeADecisionAndNeverOne()
    {
        var model = new ContextModel();
        var trace = model.Trace(1, 40, 20);
        Assert.DoesNotContain(20, trace.HeldRows);
        Assert.All(trace.HeldRows, r => Assert.InRange(r, 1, 38));
        // Every other trigger row is held: there the program was silent.
        var triggers = Enumerable.Range(1, 38).Where(r => trace.Ids[r] == ContextModel.Trigger && r != 20).ToList();
        Assert.NotEmpty(triggers);
        Assert.All(triggers.Take(6), r => Assert.Contains(r, trace.HeldRows));
        Assert.Empty(OracleTrace.ChooseHeld(trace.Ids, trace.Acts, 1, 0, 0));
    }

    [Fact]
    public void TheModelTakesTheProgramsDecisionsWhereTheContextCallsForThemAndNowhereElse()
    {
        var model = new ContextModel();
        var fit = Enumerable.Range(0, 6).Select(i => model.Trace(10 + i, 48, 12 + i, 30 + i)).ToList();
        var unseen = Enumerable.Range(0, 4).Select(i => model.Trace(70 + i, 48, 15 + i, 34 + i)).ToList();
        var head = new NormHead(Gain, 0, false, 1e-6, t => HeadRows[t]);
        var unseenBase = OracleEditor.Baseline(model, unseen);
        var unseenBefore = OracleEditor.Measure(model, unseen, unseenBase);
        Assert.Equal(0, unseenBefore.Taken);

        var lines = new List<string>();
        var result = OracleEditor.Run(model, head, fit, new OracleOptions(Rounds: 4, Margin: 1.5, Ridge: 1e-3), lines.Add);
        Assert.Equal(0, result.Before.Taken);
        Assert.Equal(result.After.Acts, result.After.Taken);
        Assert.Equal(result.After.Held, result.After.Kept);
        Assert.True(result.After.MeanMargin > 0.5, string.Join("\n", lines));
        Assert.Contains(lines, l => l.StartsWith("round 0:"));

        // On traces it was not fitted on: the flagged trigger is now followed by the program's token,
        // and the unflagged triggers and ordinary rows keep what they had.
        var after = OracleEditor.Measure(model, unseen, unseenBase);
        Assert.Equal(after.Acts, after.Taken);
        Assert.True(after.Kept >= after.Held - 1, $"{after.Text}\n{string.Join("\n", lines)}");
        Assert.Equal(0, after.FalseActs);
    }

    [Fact]
    public void DecisionsTheModelAlreadyMakesLeaveItUnchanged()
    {
        var model = new ContextModel();
        var trace = model.Trace(5, 30, 14);
        // The "program" asks for what the model would write anyway.
        int own = model.Own(trace.Ids, 14);
        var agreed = new OracleTrace(trace.Ids, [new OracleAct(14, own, own)], trace.HeldRows);
        var head = new NormHead(Gain, 0, false, 1e-6, t => HeadRows[t]);
        var lines = new List<string>();
        var result = OracleEditor.Run(model, head, [agreed], new OracleOptions(Margin: 0), lines.Add);
        Assert.Empty(result.Deltas);
        Assert.Equal(0, model.Patches);
        Assert.Contains(lines, l => l.Contains("already leads"));

        var none = OracleEditor.Run(model, head, [new OracleTrace(trace.Ids, [], trace.HeldRows)], new OracleOptions(), lines.Add);
        Assert.Empty(none.Deltas);
    }
}
