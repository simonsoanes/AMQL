using Amql.Safetensors;
using Amql.Train;
using Amql.Train.Block;

namespace Amql.Tests;

/// <summary>
/// The streamed drafter run's own bookkeeping, on the CPU with a tiny drafter and made-up sequences: a pause writes
/// the state and progress at a step boundary and a resume carries on the token schedule, the counts and the held-out
/// curve; a stop writes nothing; the per-row conditional rates; and the gate's figures and bars.
/// </summary>
public class BlockDrafterRunTests
{
    /// <summary>Sequences of random tokens and taps for the tiny drafter of <see cref="BlockDrafterTrainerTests"/>.</summary>
    internal static Func<Random, BlockSequence?> Producer(BlockDrafterTrainerTests.Setup s, int length = 13, int? limit = null)
    {
        int width = s.Ex.Taps.Length / s.Ex.Tokens.Length, made = 0;
        return r =>
        {
            if (limit is { } l && made++ >= l)
            {
                return null;
            }
            var tokens = Enumerable.Range(0, length).Select(_ => r.Next(10)).ToArray();
            var taps = Enumerable.Range(0, length * width).Select(_ => BitPattern.EncodeBf16((float)(r.NextDouble() * 2 - 1))).ToArray();
            return new BlockSequence { Tokens = tokens, Taps = taps, Source = "text" }.WithAnchors(1, s.Policy.Block, r);
        };
    }

    private static string Temp() => Path.Combine(Path.GetTempPath(), "amql-block-run-" + Guid.NewGuid().ToString("N"));

    private static BlockRunOptions Options => new() { Tokens = 260, Anchors = 8, PerSequence = 4, Warmup = 2, EvalEvery = 100, SaveEvery = 0, LearningRate = 1e-2 };

    // Scored only at the start and the end, so a run's device turns are its steps after the first.
    private static BlockRunOptions Quiet => new() { Tokens = 260, Anchors = 8, PerSequence = 4, Warmup = 2, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2 };

    [Fact]
    public void A_Paused_Run_Resumes_Where_It_Stood_And_Finishes_The_Budget()
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: true, seed: 3);
        string dir = Temp();
        try
        {
            using var b = new CpuBackend();
            int paused;
            using (var trainer = BlockDrafterTrainerTests.Trainer_(b, s))
            {
                using var pause = new CancellationTokenSource();
                int steps = 0;
                var run = new BlockDrafterRun(trainer, new BlockStream(1L << 30, s.Ex.Taps.Length / s.Ex.Tokens.Length), Producer(s), [s.Ex], Quiet, dir)
                {
                    // The pause asked for in the fourth step's turn: the run writes at the step's end and goes no further.
                    DeviceTurn = work =>
                    {
                        work();
                        if (++steps == 5)   // the first held-out score, then four steps
                        {
                            pause.Cancel();
                        }
                    },
                };
                Assert.Equal(BlockRunEnd.Paused, run.Run(new Random(1), pause.Token));
                paused = run.Step;
                Assert.Equal(4, paused);
                Assert.Equal(4, trainer.Steps);
            }
            var progress = BlockRunProgress.Read(Path.Combine(dir, "state"))!;
            Assert.False(progress.Finished);
            Assert.Equal(paused, progress.Step);
            Assert.True(progress.Tokens > 0 && progress.Tokens < Options.Tokens);

            using (var trainer = BlockDrafterTrainerTests.Trainer_(b, s))
            {
                trainer.LoadState(Path.Combine(dir, "state"));
                var stream = new BlockStream(1L << 30, s.Ex.Taps.Length / s.Ex.Tokens.Length);
                var run = new BlockDrafterRun(trainer, stream, Producer(s), [s.Ex], Options, dir);
                run.Restore(progress);
                Assert.Equal(1, run.Evals.Count);   // the first sitting's start
                Assert.Equal(progress.Tokens, stream.Tokens);
                Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(2)));
                Assert.True(run.Step > paused);
                Assert.Equal(run.Step, trainer.Steps);
                Assert.True(stream.Tokens >= Options.Tokens);
                // One curve across both sittings: the first score at 0 tokens, none repeated at the resume, the last at the end.
                var tokens = run.Evals.Select(e => e.Tokens).ToList();
                Assert.Equal(0, tokens[0]);
                Assert.Equal(tokens.Order(), tokens);
                Assert.Equal(tokens.Count, File.ReadAllLines(Path.Combine(dir, "evals.jsonl")).Length);
                Assert.Equal(stream.Tokens, tokens[^1]);
                Assert.True(run.Evals[^1].TrainerAnchorsPerSecond > 0 && run.Evals[^1].MakingTokensPerSecond > 0);
                Assert.Equal(s.Policy.Block - 1, run.Evals[^1].RowConditional.Length);
            }
            var end = BlockRunProgress.Read(Path.Combine(dir, "state"))!;
            Assert.True(end.Finished);
            Assert.True(end.Seconds >= progress.Seconds);
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
    }

    [Fact]
    public void A_Stopped_Run_Writes_No_State()
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: false, seed: 4);
        string dir = Temp();
        try
        {
            using var b = new CpuBackend();
            using var trainer = BlockDrafterTrainerTests.Trainer_(b, s);
            using var stop = new CancellationTokenSource();
            int turns = 0;
            var run = new BlockDrafterRun(trainer, new BlockStream(1L << 30, s.Ex.Taps.Length / s.Ex.Tokens.Length), Producer(s), [s.Ex], Options, dir)
            {
                DeviceTurn = work =>
                {
                    work();
                    if (++turns == 3)
                    {
                        stop.Cancel();
                    }
                },
            };
            Assert.Equal(BlockRunEnd.Stopped, run.Run(new Random(1), stop: stop.Token));
            Assert.False(Directory.Exists(Path.Combine(dir, "state")));
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
    }

    [Fact]
    public void A_Producer_With_No_More_Data_Ends_The_Run()
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: false, seed: 5);
        string dir = Temp();
        try
        {
            using var b = new CpuBackend();
            using var trainer = BlockDrafterTrainerTests.Trainer_(b, s);
            var stream = new BlockStream(1L << 30, s.Ex.Taps.Length / s.Ex.Tokens.Length);
            var run = new BlockDrafterRun(trainer, stream, Producer(s, limit: 3), [s.Ex], Options, dir);
            Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(1)));
            Assert.Equal(3 * 13, stream.Tokens);
            Assert.True(BlockRunProgress.Read(Path.Combine(dir, "state"))!.Finished);
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
    }

    [Fact]
    public void Rates_Give_Each_Row_Held_And_Given_The_Row_Before()
    {
        // Blocks of 4 (3 drafts): 4 kept none, 3 kept one, 2 kept two, 1 kept all three.
        var (held, conditional) = BlockDrafterRun.Rates([4, 3, 2, 1], 4);
        Assert.Equal([0.6, 0.3, 0.1], held.Select(x => Math.Round(x, 12)));
        Assert.Equal([0.6, 0.5, 1.0 / 3], conditional.Select(x => Math.Round(x, 12)), (a, b) => Math.Abs(a - b) < 1e-12);
        var (_, none) = BlockDrafterRun.Rates([5, 0, 0, 0], 4);
        Assert.Equal([0.0, 0.0, 0.0], none);
    }

    [Fact]
    public void The_Gate_Holds_Each_Figure_To_Its_Bar()
    {
        var gate = new BlockDrafterGate();
        var good = gate.Judge(new BlockDrafterGate.Measured(980, 1000, 12, 0, Plain: 100, InService: 150, Candidate: 160));
        Assert.True(good.Passed);
        Assert.All(good.Figures, f => Assert.True(f.Pass));

        // Today's agreement (87.6%) fails however fast the candidate is.
        var today = gate.Judge(new BlockDrafterGate.Measured(10_003, 11_424, 12, 0, Plain: 100, InService: 150, Candidate: 300));
        Assert.False(today.Passed);
        Assert.False(today.Figures.Single(f => f.Name == "agreement").Pass);

        // One reply off plain decode fails it.
        Assert.False(gate.Judge(new BlockDrafterGate.Measured(990, 1000, 12, 1, 100, 150, 200)).Passed);
        // 2% over the drafter in service is short of 3%; with none in service, 10% over plain decode is the bar.
        Assert.False(gate.Judge(new BlockDrafterGate.Measured(990, 1000, 12, 0, 100, 150, 153)).Passed);
        Assert.False(gate.Judge(new BlockDrafterGate.Measured(990, 1000, 12, 0, 100, null, 109)).Passed);
        Assert.True(gate.Judge(new BlockDrafterGate.Measured(990, 1000, 12, 0, 100, null, 111)).Passed);
        // Nothing measured passes nothing.
        Assert.False(gate.Judge(new BlockDrafterGate.Measured(0, 0, 0, 0, 0, null, 0)).Passed);
        // Margins are reported, never held to a bar.
        var withMargins = gate.Judge(new BlockDrafterGate.Measured(990, 1000, 12, 0, 100, null, 111, 0.147, 2.569, 140));
        Assert.Null(withMargins.Figures.Single(f => f.Name.StartsWith("row-1")).Pass);
        Assert.True(withMargins.Passed);
    }
}
