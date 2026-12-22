using Amql.Train;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Preference training (docs/training.md, "Preference training (DPO)"): the loss against the paper's formula worked out
/// from the logits, its gradient against central differences and against cross-entropy's, the split into micro-batches,
/// the reference's log-probabilities, what the trainer refuses, and a run whose accuracy on held-out pairs rises.
/// </summary>
public class TrainDpoTests(ITestOutputHelper output)
{
    private static readonly PreferencePair[] Pairs =
    [
        new([3, 17, 5], [9, 31, 1, 12], [7, 26]),
        new([22, 9], [4], [30, 8, 15, 2, 11]),
        new([1, 2, 3, 4], [18, 6, 21], [18, 33, 0]),
    ];

    /// <summary>References away from the model's own values, so that the margins are spread/6, −2·spread/3 and
    /// 5·spread/6: of both signs and not near 0.</summary>
    private static List<double[]> References(HybridModel m, IEnumerable<PreferencePair> pairs, double spread = 6) => pairs.Select((p, k) => new[]
    {
        m.Logprobs(p.Prompt, p.Chosen).Sum() + (k == 1 ? spread / 2 : -spread / 2),
        m.Logprobs(p.Prompt, p.Rejected).Sum() + (k - 1) * spread / 3 - (k == 1 ? spread / 6 : 0),
    }).ToList();

    [Theory]
    [InlineData(0)]
    [InlineData(3)]    // the head three rows at a time: a pair's rows fall in several chunks
    public void The_Loss_Is_The_Papers(int headRows)
    {
        using var m = new HybridModel();
        m.Model.HeadChunkRows = headRows;
        var reference = References(m, Pairs);
        const double beta = 0.4;
        var margins = Pairs.Select((p, k) => m.Logprobs(p.Prompt, p.Chosen).Sum() - reference[k][0] - (m.Logprobs(p.Prompt, p.Rejected).Sum() - reference[k][1])).ToList();
        Assert.Contains(margins, x => x > 0);
        Assert.Contains(margins, x => x < 0);
        double expected = margins.Average(x => -Math.Log(1 / (1 + Math.Exp(-beta * x))));
        var stats = new DpoStats();
        double got = m.Model.Step(DpoTrainer.BatchOf(Pairs, reference, beta, 1.0 / 3, stats), 1f, backward: false);
        output.WriteLine($"loss {got:G9}, formula {expected:G9}; margins {string.Join(", ", margins.Select(x => x.ToString("F3")))}");
        Assert.True(Math.Abs(got - expected) <= 1e-5 * Math.Max(1, expected), $"loss {got:G9}, formula {expected:G9}");
        Assert.Equal(expected, stats.Loss, 4);
        Assert.Equal(margins.Average(), stats.Margin, 4);
        Assert.Equal(margins.Count(x => x > 0) / 3.0, stats.Accuracy, 10);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void The_Gradient_Matches_Central_Differences(bool recompute)
    {
        using var m = new HybridModel(recompute: recompute);
        m.Model.HeadChunkRows = 4;
        // β = 1 makes the coupling strong: σ(−β·m) changes with every weight probed.
        double worst = m.CheckAgainstDifferences(DpoTrainer.BatchOf(Pairs, References(m, Pairs, 1), 1.0, 1.0 / 3, new DpoStats()));
        output.WriteLine($"largest elements within {worst:P2} of the difference quotient");
    }

    /// <summary>
    /// A pair's gradient is β·σ(−β·m) times (cross-entropy's on the chosen completion minus the rejected one's), summed
    /// over tokens. At the reference (m = 0) that is β/2 times it; and for any margin, gradient/β tends to one half of it
    /// as β goes to 0. The right-hand side is the existing cross-entropy path, run on each side alone.
    /// </summary>
    [Fact]
    public void At_The_Reference_And_As_Beta_Falls_The_Gradient_Is_Half_Of_Cross_Entropys_Difference()
    {
        using var m = new HybridModel();
        TokenBatch Imitate(Func<PreferencePair, int[]> side) => Trainer.BatchOf(Pairs.Select(p =>
        {
            int[] all = [.. p.Prompt, .. side(p)];
            return new TrainSequence(all, all.Select((_, i) => i >= p.Prompt.Length).ToArray());
        }).ToList(), [0, 1, 2], 24);
        var expected = m.Gradients((Imitate(p => p.Chosen), 0.5f), (Imitate(p => p.Rejected), -0.5f));

        Dictionary<string, float[]> Over(double beta, List<double[]> reference) =>
            m.Gradients((DpoTrainer.BatchOf(Pairs, reference, beta, 1, new DpoStats()), 1f))
                .ToDictionary(g => g.Key, g => g.Value.Select(v => (float)(v / beta)).ToArray());

        var own = References(m, Pairs, 0);
        double atReference = HybridModel.Difference(expected, Over(0.1, own));
        var away = References(m, Pairs, 6);
        double large = HybridModel.Difference(expected, Over(0.1, away)), small = HybridModel.Difference(expected, Over(1e-4, away));
        output.WriteLine($"difference at the reference {atReference:G3}; away from it: beta 0.1 {large:G3}, beta 1e-4 {small:G3}");
        Assert.True(atReference < 1e-4, $"{atReference}");
        Assert.True(small < 1e-3 && large > 20 * small, $"beta 0.1 {large}, beta 1e-4 {small}");
    }

    [Fact]
    public void Pairs_Split_Into_Micro_Batches_Give_The_Same_Step()
    {
        using var m = new HybridModel();
        var log = new List<DpoRecord>();
        var trainer = new DpoTrainer(m.Model, Pairs, [], new DpoOptions { Beta = 0.5 }, 1, (_, p) => { if (p is DpoRecord r) log.Add(r); });
        Assert.True(trainer.PrepareReference(m.Dir.Path, resumed: false, new PauseControl()));
        // Away from the reference, so the margins matter.
        var p0 = m.Model.Parameters.Find("target.decoder_stack/2.mlp.down_proj.weight")!;
        m.Cpu.Upload(p0.Value, p0.Value.ToArray().Select((v, i) => v + 0.05f * MathF.Sin(i)).ToArray());
        double Loss(List<TokenBatch> batches) => batches.Sum(b => m.Model.Step(b, 1f, backward: false));
        double whole = Loss(trainer.Batches(1, [[0, 1, 2]]));
        trainer.StepDone(1);
        double split = Loss(trainer.Batches(2, [[0], [1], [2]]));
        trainer.StepDone(2);
        Assert.Equal(whole, split, 5);
        Assert.Equal(3, log[1].Pairs);
        Assert.Equal(log[0].Margin, log[1].Margin, 4);
        Assert.NotEqual(0, log[0].Margin, 2);
        var one = m.Gradients(trainer.Batches(3, [[0, 1, 2]]).Select(b => (b, 1f)).ToArray());
        var three = m.Gradients(trainer.Batches(3, [[0], [1], [2]]).Select(b => (b, 1f)).ToArray());
        double difference = HybridModel.Difference(one, three);
        output.WriteLine($"split against whole: gradients within {difference:G3}");
        Assert.True(difference < 1e-4, $"{difference}");
    }

    [Fact]
    public void The_Reference_Is_The_Starting_Weights_And_Is_Read_Back_Not_Recomputed()
    {
        using var m = new HybridModel();
        var log = new List<DpoRecord>();
        DpoTrainer Of(PreferencePair[] train, PreferencePair[] eval) =>
            new(m.Model, train, eval, new DpoOptions(), 2, (_, p) => { if (p is DpoRecord r) log.Add(r); });
        Assert.Throws<InvalidDataException>(() => Of(Pairs, Pairs).PrepareReference(m.Dir.Path, resumed: true, new PauseControl()));
        var first = Of(Pairs, Pairs);
        Assert.True(first.PrepareReference(m.Dir.Path, resumed: false, new PauseControl()));
        double start = first.Evaluate(0);
        Assert.Equal(Math.Log(2), start, 5);    // no margin at the reference
        Assert.True(Math.Abs(log[0].Margin) < 1e-4);

        // Moved weights: the margin is against the start, on both the first trainer and one that read the file.
        var before = Pairs.Select(p => m.Logprobs(p.Prompt, p.Chosen).Sum() - m.Logprobs(p.Prompt, p.Rejected).Sum()).ToList();
        var w = m.Model.Parameters.Find("target.decoder_stack/2.mlp.down_proj.weight")!;
        m.Cpu.Upload(w.Value, w.Value.ToArray().Select((v, i) => v + 0.05f * MathF.Sin(i)).ToArray());
        double expected = Pairs.Select((p, k) => m.Logprobs(p.Prompt, p.Chosen).Sum() - m.Logprobs(p.Prompt, p.Rejected).Sum() - before[k]).Average();
        double moved = first.Evaluate(1);
        var second = Of(Pairs, Pairs);
        Assert.True(second.PrepareReference(m.Dir.Path, resumed: true, new PauseControl()));
        Assert.Equal(moved, second.Evaluate(1));
        Assert.Equal(expected, log[1].Margin, 4);

        // Other pairs than the file's are refused by name.
        Assert.Contains("training pairs", Assert.Throws<InvalidDataException>(() => Of(Pairs[..2], Pairs).PrepareReference(m.Dir.Path, true, new PauseControl())).Message);
        Assert.Contains("evaluation pairs", Assert.Throws<InvalidDataException>(() => Of(Pairs, []).PrepareReference(m.Dir.Path, true, new PauseControl())).Message);
        var stop = new PauseControl();
        stop.Request("Ctrl+C");
        Assert.False(Of(Pairs, []).PrepareReference(Path.Combine(m.Dir.Path, "never"), false, stop));
        Assert.False(Directory.Exists(Path.Combine(m.Dir.Path, "never")));
    }

    /// <summary>
    /// The whole loop: chosen completions sampled from a perturbed copy of the model, rejected ones from the model itself;
    /// 512 pairs seen once, and 128 from other prompts held out. The best any scorer can do on the held-out pairs is the
    /// true log-ratio of the two models that wrote them, printed beside the result: the two overlap, so it is not 100%.
    /// (On 48 pairs seen ten times the run memorised them: 98% on those, 62.5% held out.)
    /// </summary>
    [Fact]
    public void A_Run_Raises_The_Accuracy_On_Held_Out_Pairs()
    {
        using var m = new HybridModel();
        using var other = TokenPolicy.Open(m.Plan, m.Store, m.Perturbation(0.6, 99), gpu: false);
        using var self = TokenPolicy.Open(m.Plan, m.Store, null, gpu: false);
        var rng = new Random(8);
        var prompts = Enumerable.Range(0, 640).Select(_ => Enumerable.Range(0, 2 + rng.Next(3)).Select(_ => rng.Next(HybridModel.Vocab)).ToArray()).ToList();
        var limits = Enumerable.Repeat(8, prompts.Count).ToList();
        var chosen = other.Sample(prompts, limits, new HashSet<int>(), rng);
        var rejected = self.Sample(prompts, limits, new HashSet<int>(), rng);
        var pairs = prompts.Select((p, i) => new PreferencePair(p, chosen[i].Tokens, rejected[i].Tokens)).ToList();
        var (train, held) = (pairs[..512], pairs[512..]);

        double Best(IReadOnlyList<PreferencePair> some)
        {
            List<(int[], int[])> items = some.SelectMany(p => new[] { (p.Prompt, p.Chosen), (p.Prompt, p.Rejected) }).ToList();
            var ratio = other.Score(items).Zip(self.Score(items), (a, b) => a.Sum(x => (double)x) - b.Sum(x => (double)x)).ToList();
            return Enumerable.Range(0, some.Count).Count(k => ratio[2 * k] > ratio[2 * k + 1]) / (double)some.Count;
        }
        double ceiling = Best(held);

        var steps = new List<DpoRecord>();
        var evals = new List<DpoRecord>();
        void Log(string kind, object payload)
        {
            if (payload is DpoRecord r) (kind == "dpo" ? steps : evals).Add(r);
        }
        var state = new TrainState
        {
            Options = new TrainOptions
            {
                Steps = 64, LearningRate = 1e-3, MinLearningRate = 1e-3, WarmupSteps = 0, Schedule = LrSchedule.Constant,
                Batch = 4, Accumulate = 2, SeqLen = 24, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 16, Dpo = new DpoOptions { Beta = 0.1 },
            },
        };
        string run = Path.Combine(m.Dir.Path, "run");
        var dpo = new DpoTrainer(m.Model, train, held, state.Options.Dpo, 4, Log);
        Assert.True(dpo.PrepareReference(run, false, new PauseControl()));
        static List<TrainSequence> Counted(List<PreferencePair> p) => p.Select(x => new TrainSequence(x.Prompt, new bool[x.Prompt.Length])).ToList();
        var final = new Trainer(m.Model, state, Counted(train), Counted(held), run, Log)
        {
            Batches = dpo.Batches, Evaluation = () => dpo.Evaluate(state.Step), StepDone = dpo.StepDone,
        }.Run(new PauseControl());
        foreach (var e in evals)
        {
            output.WriteLine($"held out, step {e.Step}: loss {e.Loss:F4} margin {e.Margin:F3} accuracy {e.Accuracy:P1} chosen {e.ChosenShift:F2} rejected {e.RejectedShift:F2}");
        }
        output.WriteLine($"the true log-ratio orders {ceiling:P1} of the held-out pairs");
        output.WriteLine($"training: loss {steps[0].Loss:F4} -> {steps[^1].Loss:F4}, accuracy {steps.TakeLast(6).Average(s => s.Accuracy):P1} over the last 6 steps");
        Assert.True(final.Finished);
        Assert.Equal(64, steps.Count);
        Assert.Equal(new[] { 0, 16, 32, 48, 64 }, evals.Select(e => e.Step));
        Assert.Equal(Math.Log(2), evals[0].Loss, 4);
        Assert.All(steps, s => Assert.Equal(8, s.Pairs));
        // The step's loss is the mean over its pairs, whatever the micro-batches.
        Assert.All(final.History.Zip(steps), x => Assert.Equal(x.Second.Loss, x.First.Loss, 5));
        Assert.True(evals[^1].Accuracy >= 0.7, $"held-out accuracy {evals[^1].Accuracy:P1} (chance is 50%)");
        Assert.True(evals[^1].Loss < evals[0].Loss - 0.02 && evals[^1].Margin > 0.5, $"held-out loss {evals[^1].Loss:F4}, margin {evals[^1].Margin:F3}");
    }

    [Fact]
    public void The_Trainer_Refuses_What_It_Is_Not_Built_With()
    {
        TrainOptions Options(Action<TrainOptions>? change = null)
        {
            var o = new TrainOptions { Steps = 1, Dpo = new DpoOptions() };
            change?.Invoke(o);
            return o;
        }
        string? Why(TrainOptions o, bool tp = false, bool dp = false, bool stream = false, bool classify = false, bool persona = false, bool rows = false) =>
            Trainer.ObjectiveRefusal(o, tp, dp, stream, classify, persona, rows);
        Assert.Null(Why(Options()));
        Assert.Null(Why(new TrainOptions { Teacher = "t" }, tp: true));     // neither objective: not this check's business
        Assert.Contains("--reward", Why(Options(o => o.Grpo = new GrpoOptions())));
        Assert.Contains("--teacher", Why(Options(o => o.Teacher = "t")));
        Assert.Contains("--nvfp4 native", Why(Options(o => o.Nvfp4Native = true)));
        Assert.Contains("--optimizer sven", Why(Options(o => o.Optimizer = Optimizer.Sven)));
        Assert.Contains("--tp", Why(Options(), tp: true));
        Assert.Contains("--dp", Why(Options(), dp: true));
        Assert.Contains("--stream", Why(Options(), stream: true));
        Assert.Contains("--classify", Why(Options(), classify: true));
        Assert.Contains("--persona", Why(Options(), persona: true));
        Assert.Contains("--train-rows", Why(Options(), rows: true));
        Assert.StartsWith("--reward does not run with --tp", Why(new TrainOptions { Grpo = new GrpoOptions() }, tp: true));

        // Run itself refuses, before anything is trained.
        using var m = new HybridModel();
        var data = new List<TrainSequence> { new([1, 2, 3], [false, true, true]) };
        Trainer Of(TrainOptions o) => new(m.Model, new TrainState { Options = o }, data, [], Path.Combine(m.Dir.Path, "r"), (_, _) => { }) { Batches = (_, _) => [] };
        Assert.Throws<NotSupportedException>(() => Of(Options(o => o.Grpo = new GrpoOptions())).Run(new PauseControl()));
        Assert.Throws<NotSupportedException>(() => Of(Options(o => o.DataParallel = new DataParallelSettings())).Run(new PauseControl()));
        Assert.Throws<NotSupportedException>(() => Of(Options(o => o.TrainRows = [1])).Run(new PauseControl()));
        // An objective in the options without its batches would train the data with cross-entropy: refused.
        Assert.Throws<InvalidOperationException>(() =>
            new Trainer(m.Model, new TrainState { Options = Options() }, data, [], Path.Combine(m.Dir.Path, "r"), (_, _) => { }).Run(new PauseControl()));
    }
}
