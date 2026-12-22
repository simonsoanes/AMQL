using Amql.Train;
using Xunit.Abstractions;

namespace Amql.Tests;

/// <summary>
/// Reward training (docs/training.md, "Reward training (GRPO)"): the advantages and the loss against the paper's formulas
/// worked out from the logits, the gradient against central differences and against cross-entropy's, the reward sources
/// and how a scorer fails, and a run whose mean reward rises.
/// </summary>
public class TrainGrpoTests(ITestOutputHelper output)
{
    private static readonly int[][] Prompts = [[3, 17, 5], [3, 17, 5], [22, 9], [22, 9]];
    private static readonly int[][] Completions = [[9, 31, 1, 12, 6], [7, 26], [4, 4, 19], [30, 8, 15, 2]];
    private static readonly double[] Advantages = [1.2, -0.9, 0.7, -1.4];

    /// <summary>The completions as samples whose sampler and reference differ from the trainer: the log ratios cycle
    /// through values well inside and well outside ln 0.8 and ln 1.2, away from the clip's kinks.</summary>
    private static (List<PolicySample> Samples, float[][] Reference) Drawn(HybridModel m)
    {
        double[] gaps = [0.05, 0.5, -0.1, -0.6];
        int token = 0;
        var samples = new List<PolicySample>();
        var reference = new List<float[]>();
        for (int i = 0; i < Prompts.Length; i++)
        {
            var own = m.Logprobs(Prompts[i], Completions[i]);
            samples.Add(new PolicySample(Completions[i], own.Select(l => (float)(l - gaps[token++ % 4])).ToArray(), false));
            reference.Add(own.Select((l, j) => (float)(l + 0.4 * Math.Sin(3 * i + j + 1))).ToArray());
        }
        return (samples, reference.ToArray());
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.5)]
    public void The_Loss_Is_The_Papers(double kl)
    {
        using var m = new HybridModel();
        m.Model.HeadChunkRows = 3;
        var (samples, reference) = Drawn(m);
        const double clip = 0.2;
        double expected = 0, klSum = 0;
        int clipped = 0, tokens = 0;
        for (int i = 0; i < 4; i++)
        {
            var own = m.Logprobs(Prompts[i], Completions[i]);
            for (int t = 0; t < own.Length; t++)
            {
                double r = Math.Exp(own[t] - samples[i].Logprobs[t]);
                double surrogate = Math.Min(r * Advantages[i], Math.Clamp(r, 1 - clip, 1 + clip) * Advantages[i]);
                double q = Math.Exp(reference[i][t] - own[t]);
                double divergence = q - Math.Log(q) - 1;
                expected -= (surrogate - kl * divergence) / (4 * own.Length);     // 2 prompts of a group of 2
                clipped += surrogate < r * Advantages[i] - 1e-9 ? 1 : 0;
                klSum += divergence;
                tokens++;
            }
        }
        var stats = new GrpoStats();
        double got = m.Model.Step(GrpoTrainer.BatchOf(Prompts, samples, Advantages, reference, 0.25, clip, kl, stats), 1f, backward: false);
        output.WriteLine($"kl {kl}: loss {got:G9}, formula {expected:G9}; {clipped} of {tokens} tokens clipped");
        Assert.True(Math.Abs(got - expected) <= 1e-5, $"loss {got:G9}, formula {expected:G9}");
        Assert.InRange(clipped, 2, tokens - 2);
        Assert.Equal((tokens, clipped), (stats.Tokens, stats.Clipped));
        Assert.Equal(kl > 0 ? klSum : 0, stats.KlSum, 4);
        Assert.Equal(0.6, stats.AbsLogRatioMax, 3);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.5)]
    public void The_Gradient_Matches_Central_Differences(double kl)
    {
        using var m = new HybridModel();
        m.Model.HeadChunkRows = 4;
        var (samples, reference) = Drawn(m);
        double worst = m.CheckAgainstDifferences(GrpoTrainer.BatchOf(Prompts, samples, Advantages, reference, 0.25, 0.2, kl, new GrpoStats()));
        output.WriteLine($"kl {kl}: largest elements within {worst:P2} of the difference quotient");
    }

    /// <summary>Advantage 1, ratio 1, no KL and equal lengths: the surrogate's gradient is imitation of the samples, the
    /// existing cross-entropy path with weight 1/targets. And the parts that must give nothing give exactly nothing.</summary>
    [Fact]
    public void Degenerate_Cases_Equal_Cross_Entropy_Or_Nothing()
    {
        using var m = new HybridModel();
        int[][] prompts = [[3, 17, 5], [22, 9]], completions = [[9, 31, 1, 12], [30, 8, 15, 2]];
        var own = prompts.Zip(completions, (p, c) => m.Logprobs(p, c).Select(x => (float)x).ToArray()).ToArray();
        var samples = completions.Zip(own, (c, l) => new PolicySample(c, l, false)).ToList();
        var ce = m.Gradients((Trainer.BatchOf(prompts.Zip(completions, (p, c) =>
        {
            int[] all = [.. p, .. c];
            return new TrainSequence(all, all.Select((_, i) => i >= p.Length).ToArray());
        }).ToList(), [0, 1], 24), 1f / 8));
        Dictionary<string, float[]> Of(double[] advantages, double kl, List<PolicySample>? drawn = null) =>
            m.Gradients((GrpoTrainer.BatchOf(prompts, drawn ?? samples, advantages, own, 0.5, 0.2, kl, new GrpoStats()), 1f));
        double difference = HybridModel.Difference(ce, Of([1, 1], 0));
        output.WriteLine($"advantage 1, ratio 1: within {difference:G3} of cross-entropy's gradient");
        Assert.True(difference < 1e-4, $"{difference}");
        Assert.Equal(1, HybridModel.Difference(ce, Of([2, 2], 0)), 3);     // and twice the advantage is twice the gradient
        static double Largest(Dictionary<string, float[]> g) => g.Values.Max(v => v.Max(x => Math.Abs((double)x)));
        Assert.Equal(0, Largest(Of([0, 0], 0)));        // equal rewards
        double scale = Largest(ce);
        Assert.True(Largest(Of([0, 0], 1)) < 1e-4 * scale);   // the KL's gradient at the reference itself
        // Every ratio past the bound its advantage pushes to: clipped, no gradient. Past the other bound: not clipped.
        var above = samples.Select(s => s with { Logprobs = s.Logprobs.Select(l => l - 0.5f).ToArray() }).ToList();
        Assert.Equal(0, Largest(Of([1, 1], 0, above)));
        Assert.True(Largest(Of([-1, -1], 0, above)) > scale);
    }

    [Fact]
    public void Advantages_Are_Standard_Scores_Of_The_Group()
    {
        var a = GrpoObjective.Advantages([1, 0, 0, 1, 1, 0, 0, 0], out bool zero);
        Assert.False(zero);
        double std = Math.Sqrt(0.375 * 0.625);
        Assert.Equal(0.625 / std, a[0], 4);
        Assert.Equal(-0.375 / std, a[1], 4);
        Assert.Equal(0, a.Sum(), 10);
        Assert.Equal(new double[3], GrpoObjective.Advantages([0.1, 0.1, 0.1], out zero));
        Assert.True(zero);
    }

    [Fact]
    public void The_Built_In_Reward_Matches_Or_Not_Less_The_Length_Penalty()
    {
        static RewardItem Item(string completion, int tokens, string? expect = null, string? regex = null) => new(new RewardPrompt([1], "p", expect, regex), completion, tokens);
        var plain = new ExpectReward(0, 10);
        Assert.Equal(new double[] { 1, 1, 0, 1, 0, 0 }, plain.Score([
            Item("42", 1, "42"), Item("  New\n York ", 3, "new york"), Item("It is 42", 3, "42"),
            Item("so the answer is 42.", 5, regex: @"\b42\b"), Item("421", 2, regex: @"\b42\b"), Item("YES", 1, regex: "yes")]));
        Assert.Equal(new[] { 0.9, -0.2 }, new ExpectReward(0.2, 10).Score([Item("a", 5, "a"), Item("b", 10, "a")]).Select(x => Math.Round(x, 10)));
    }

    // ── a scorer outside the process ─────────────────────────────────────

    /// <summary>A scorer as a script of the system's own shell: 1 for each completion that holds <c>good</c>, else 0.5.</summary>
    internal static string Scorer(string dir, string name, string windows, string unix)
    {
        if (OperatingSystem.IsWindows())
        {
            string ps = Path.Combine(dir, name + ".ps1");
            File.WriteAllText(ps, windows);
            return $"powershell -NoProfile -ExecutionPolicy Bypass -File \"{ps}\"";
        }
        string sh = Path.Combine(dir, name + ".sh");
        File.WriteAllText(sh, unix);
        return $"sh \"{sh}\"";
    }

    private static RewardItem[] Some(int n) => Enumerable.Range(0, n)
        .Select(i => new RewardItem(new RewardPrompt([1], $"prompt \"{i}\"\nwith é"), i % 3 == 0 ? $"good\n{i}" : $"other {i}", 2)).ToArray();

    [Fact]
    public void A_Scorer_Is_Given_Json_Lines_And_Gives_Numbers()
    {
        using var dir = new TempDir();
        string seen = Path.Combine(dir.Path, "seen.jsonl");
        string command = Scorer(dir.Path, "score",
            $"$out = New-Object IO.StreamWriter('{seen}')\n$in = New-Object IO.StreamReader([Console]::OpenStandardInput())\n" +
            "while ($null -ne ($l = $in.ReadLine())) { $out.WriteLine($l); if ($l.Contains('good')) { '1' } else { '5e-1'; '' } }\n$out.Close()\n[Console]::Error.WriteLine('done')",
            $"while IFS= read -r l; do printf '%s\\n' \"$l\" >> '{seen}'; case \"$l\" in *good*) echo 1;; *) echo 5e-1; echo;; esac; done; echo done >&2");
        var items = Some(300);
        var scores = new CommandReward(command, TimeSpan.FromSeconds(60)).Score(items);
        Assert.Equal(items.Select((_, i) => i % 3 == 0 ? 1 : 0.5), scores);
        var lines = File.ReadAllLines(seen).Select(l => System.Text.Json.Nodes.JsonNode.Parse(l)!).ToList();
        Assert.Equal(items.Select(i => (i.Prompt.Text, i.Completion)), lines.Select(l => ((string)l["prompt"]!, (string)l["completion"]!)));
    }

    [Theory]
    [InlineData("'1'", "echo 1", "1 lines for 4")]
    [InlineData("'1';'2';'NaN';'3'", "echo 1; echo 2; echo NaN; echo 3", "line 3 is not a finite number")]
    [InlineData("[Console]::Error.WriteLine('no model'); exit 3", "echo no model >&2; exit 3", "code 3")]
    public void A_Scorer_That_Fails_Is_Named(string windows, string unix, string expected)
    {
        using var dir = new TempDir();
        var e = Assert.Throws<RewardException>(() => new CommandReward(Scorer(dir.Path, "bad", windows, unix), TimeSpan.FromSeconds(60)).Score(Some(4)));
        Assert.Contains(expected, e.Message);
        if (expected == "code 3")
        {
            Assert.Contains("no model", e.Message);
        }
    }

    [Fact]
    public void A_Scorer_That_Hangs_Is_Stopped()
    {
        using var dir = new TempDir();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var e = Assert.Throws<RewardException>(() =>
            new CommandReward(Scorer(dir.Path, "slow", "Start-Sleep 120", "sleep 120"), TimeSpan.FromSeconds(1.5)).Score(Some(2)));
        Assert.Contains("within 1.5 s", e.Message);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(30), $"{sw.Elapsed}");
    }

    // ── the loop ─────────────────────────────────────────────────────────

    /// <summary>Tokens as letters, so a pattern can read a completion: token t is the letter 'a' + t mod 26.</summary>
    private static string Letters(int[] tokens) => string.Concat(tokens.Select(t => (char)('a' + t % 26)));

    private static TrainOptions Options(int steps, double kl = 0, int sync = 1) => new()
    {
        Steps = steps, LearningRate = 1e-3, MinLearningRate = 1e-3, WarmupSteps = 0, Schedule = LrSchedule.Constant,
        Batch = 4, Accumulate = 2, SeqLen = 24, SaveEvery = 0, SaveMinutes = 0, EvalEvery = 0, Seed = 5,
        Grpo = new GrpoOptions { Kl = kl, Sampling = new OnPolicyOptions { Samples = 8, MaxNewTokens = 6, SyncEvery = sync } },
    };

    private static List<RewardPrompt> LetterPrompts(int n, int seed, string pattern)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => Enumerable.Range(0, 2 + rng.Next(3)).Select(_ => rng.Next(HybridModel.Vocab)).ToArray())
            .Select(t => new RewardPrompt(t, Letters(t), null, pattern)).ToList();
    }

    private static List<TrainSequence> Counted(List<RewardPrompt> p) => p.Select(x => new TrainSequence(x.Tokens, new bool[x.Tokens.Length])).ToList();

    [Theory]
    [InlineData(0.0, 1)]
    [InlineData(0.1, 1)]
    [InlineData(0.0, 3)]
    public void A_Run_Raises_The_Mean_Reward(double kl, int sync)
    {
        using var m = new HybridModel();
        // "a" is token 0 or 26: about one completion in ten holds one at the start.
        var prompts = LetterPrompts(32, 1, "a");
        var held = LetterPrompts(16, 2, "a");
        var records = new List<GrpoRecord>();
        var rollouts = new List<SampleRecord>();
        double largest = 0;
        void Log(string kind, object payload)
        {
            if (payload is GrpoRecord r) records.Add(r);
            if (payload is SampleRecord s) rollouts.Add(s);
            if (kind == "ratios") largest = Math.Max(largest, (double)payload.GetType().GetProperty("maxAbsLogRatio")!.GetValue(payload)!);
        }
        var o = Options(60, kl, sync);
        var state = new TrainState { Options = o };
        var pause = new PauseControl();
        using var reference = kl > 0 ? TokenPolicy.Open(m.Plan, m.Store, null, gpu: false) : null;
        using var grpo = new GrpoTrainer(m.Model, m.Plan, m.Store, null, reference, new ExpectReward(0, 6), Letters, prompts, new HashSet<int>(), 24, 5, false,
            o.Grpo!, pause, Log);
        double before = grpo.Evaluate(0, held, 32)!.Value;
        var final = new Trainer(m.Model, state, Counted(prompts), [], Path.Combine(m.Dir.Path, "run"), Log)
        {
            Batches = grpo.Rollout, StepDone = grpo.StepDone, EvalHigherIsBetter = true,
        }.Run(pause);
        double after = grpo.Evaluate(60, held, 32)!.Value;
        output.WriteLine($"kl {kl}, sync {sync}: held-out mean reward {before:F3} -> {after:F3} (512 continuations); training {records.Take(5).Average(r => r.MeanReward):F3} -> " +
                         $"{records.TakeLast(5).Average(r => r.MeanReward):F3}; groups without a difference {records.Sum(r => r.ZeroGroups)} of {records.Sum(r => r.Groups)}; " +
                         $"largest |log r| {largest:G3}; clipped up to {records.Max(r => r.ClippedShare):P1}; KL {records[^1].Kl?.ToString("F4") ?? "-"}");
        Assert.True(final.Finished);
        Assert.Equal(60, records.Count);
        Assert.Equal(60, rollouts.Count);
        Assert.All(rollouts, r => Assert.Equal((64, 384), (r.Sequences, r.Tokens)));
        Assert.All(records, r => Assert.Equal((8, r.ZeroGroups / 8.0, kl > 0), (r.Groups, r.ZeroShare, r.Kl is not null)));
        Assert.True(after > before + 0.25, $"held-out mean reward {before:F3} -> {after:F3}");
        if (sync == 1)
        {
            // The sampler holds the weights being trained: the ratios are 1 and nothing is clipped.
            Assert.True(largest < 1e-4, $"{largest}");
            Assert.All(records, r => Assert.Equal(0, r.ClippedShare));
        }
        else
        {
            Assert.True(largest > 1e-3, "a stale sampler should show in the ratios");
        }
        if (kl > 0)
        {
            Assert.True(records[0].Kl < 1e-6 && records[^1].Kl > 1e-3, $"KL {records[0].Kl} -> {records[^1].Kl}");
        }
    }

    /// <summary>Rewards that are all equal: counted, no gradient, and (AdamW without momentum yet) no weight moves.</summary>
    [Fact]
    public void Groups_Without_A_Difference_Contribute_Nothing()
    {
        using var m = new HybridModel();
        var prompts = LetterPrompts(8, 1, "[0-9]");     // never matches: every reward 0
        var records = new List<GrpoRecord>();
        var before = m.Model.Parameters.Trainable.ToDictionary(p => p.Key, p => p.Value.ToArray());
        var o = Options(2);
        var pause = new PauseControl();
        using var grpo = new GrpoTrainer(m.Model, m.Plan, m.Store, null, null, new ExpectReward(0, 6), Letters, prompts, new HashSet<int>(), 24, 5, false,
            o.Grpo!, pause, (_, p) => { if (p is GrpoRecord r) records.Add(r); });
        var final = new Trainer(m.Model, new TrainState { Options = o }, Counted(prompts), [], Path.Combine(m.Dir.Path, "run"), (_, _) => { })
        {
            Batches = grpo.Rollout, StepDone = grpo.StepDone,
        }.Run(pause);
        Assert.True(final.Finished);
        Assert.All(records, r => Assert.Equal((8, 8, 1.0, 0.0), (r.Groups, r.ZeroGroups, r.ZeroShare, r.MeanReward)));
        Assert.All(final.History, h => Assert.Equal(0, h.GradNorm));
        Assert.All(m.Model.Parameters.Trainable, p => Assert.Equal(before[p.Key], p.Value.ToArray()));
    }

    private sealed class FailsOnCall(IRewardSource inner, int call) : IRewardSource
    {
        private int _calls;
        public double[] Score(IReadOnlyList<RewardItem> items) => ++_calls == call ? throw new RewardException("the scorer is away") : inner.Score(items);
    }

    /// <summary>A scorer that fails at step 3, or in the evaluation after step 2: the run stops at step 2 with a checkpoint
    /// and the reason, no weight having moved since, and no evaluation is recorded for the one that failed.</summary>
    [Theory]
    [InlineData(4, false)]     // calls: evaluation at step 0, steps 1 and 2, then the evaluation at step 2 (4)
    [InlineData(5, true)]      // ... and step 3 (5)
    public void A_Failed_Reward_Pauses_At_The_Last_Finished_Step(int call, bool evaluated)
    {
        using var m = new HybridModel();
        var prompts = LetterPrompts(8, 1, "a");
        var o = Options(6);
        o.EvalEvery = 2;
        var state = new TrainState { Options = o };
        var pause = new PauseControl();
        string run = Path.Combine(m.Dir.Path, "run");
        using var grpo = new GrpoTrainer(m.Model, m.Plan, m.Store, null, null, new FailsOnCall(new ExpectReward(0, 6), call), Letters, prompts, new HashSet<int>(), 24, 5,
            false, o.Grpo!, pause, (_, _) => { });
        var final = new Trainer(m.Model, state, Counted(prompts), Counted(prompts), run, (_, _) => { })
        {
            Batches = grpo.Rollout, StepDone = grpo.StepDone, EvalHigherIsBetter = true, Evaluation = () => grpo.Evaluate(state.Step, prompts),
        }.Run(pause);
        Assert.False(final.Finished);
        Assert.Equal((2, "the scorer is away", "the scorer is away"), (final.Step, final.StoppedBecause, grpo.Failure));
        Assert.Equal(evaluated, final.History[^1].Eval is not null);
        var saved = Trainer.ReadState(Trainer.LatestCheckpoint(run)!);
        Assert.Equal(2, saved.Step);
        Assert.True(double.IsFinite(saved.BestEval!.Value));
        if (evaluated)
        {
            Assert.Equal(final.History.Select(h => h.Eval).OfType<double>().Append(grpoStart(final)).Max(), saved.BestEval.Value, 10);
        }

        static double grpoStart(TrainState s) => s.BestStep == 0 ? s.BestEval!.Value : double.NegativeInfinity;
    }

    [Fact]
    public void Options_Out_Of_Range_Are_Refused()
    {
        using var m = new HybridModel();
        GrpoTrainer Of(Action<GrpoOptions> change)
        {
            var g = new GrpoOptions();
            change(g);
            return new GrpoTrainer(m.Model, m.Plan, m.Store, null, null, new ExpectReward(0, 6), Letters, LetterPrompts(1, 1, "a"), new HashSet<int>(), 24, 5, false, g,
                new PauseControl(), (_, _) => { });
        }
        Assert.Contains("at least 2", Assert.Throws<ArgumentException>(() => Of(g => g.Sampling.Samples = 1)).Message);
        Assert.Contains("--grpo-clip", Assert.Throws<ArgumentException>(() => Of(g => g.Clip = 0)).Message);
        Assert.Contains("--grpo-kl", Assert.Throws<ArgumentException>(() => Of(g => g.Kl = -1)).Message);
        Assert.Contains("reference", Assert.Throws<ArgumentException>(() => Of(g => g.Kl = 0.1)).Message);
    }
}
