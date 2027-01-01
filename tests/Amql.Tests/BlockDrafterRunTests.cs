using System.Text.Json;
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

    /// <summary>A finished run's weights, step count and each step's gradient norm before its update, on made-up
    /// sequences of <paramref name="length"/> tokens (block 4: length − 4 anchors each).</summary>
    private static (Dictionary<string, float[]> Weights, int Steps, int TrainerSteps, List<double> Norms) Finished(BlockRunOptions o, int length = 13, bool selector = false)
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: true, seed: 7);
        if (selector)
        {
            s = BlockDrafterTrainerTests.WithSelector_(s, 9);
        }
        string dir = Temp();
        try
        {
            using var b = new CpuBackend();
            // Both trainers weigh rows by a decay (3.0); the selector's weight is the run's to set each step.
            using var trainer = selector ? BlockDrafterTrainerTests.SelectorTrainer_(b, s, 1.0) : BlockDrafterTrainerTests.Trainer_(b, s);
            var norms = new List<double>();
            var run = new BlockDrafterRun(trainer, new BlockStream(1L << 30, s.Ex.Taps.Length / s.Ex.Tokens.Length), Producer(s, length: length), [s.Ex], o, dir)
            {
                BeforeUpdate = () => norms.Add(trainer.GradNorm()),
            };
            Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(5)));
            return (trainer.Weights(), run.Step, trainer.Steps, norms);
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
    }

    private static double Largest(Dictionary<string, float[]> a, Dictionary<string, float[]> b) =>
        a.Max(kv => kv.Value.Zip(b[kv.Key], (x, y) => Math.Abs(x - y) / Math.Max(1e-3, Math.Abs(y))).DefaultIfEmpty(0).Max());

    private static BlockRunOptions Recipe(int anchors, int accumulate, float clip, float beta1 = 0.9f, float beta2 = 0.95f) => new()
    {
        Tokens = 400, Anchors = anchors, Accumulate = accumulate, PerSequence = 4, Warmup = 3, EvalEvery = 100_000, SaveEvery = 0,
        LearningRate = 1e-2, Clip = clip, Beta1 = beta1, Beta2 = beta2,
    };

    [Fact]
    public void Accumulated_Pieces_Make_The_Same_Step_As_One_Piece_Of_Their_Size()
    {
        // Sequences of 9 anchors, 4 drawn from each: 3 pieces of 5 anchors (an example split across two pieces)
        // against 1 piece of 15. Without the clip, each step's gradient norm before its update is the same (a
        // piece scaled by its own share instead of the step's would differ by the number of pieces); with a clip
        // small enough to act on every step, the weights end the same, and the schedule counts optimiser steps.
        var one = Finished(Recipe(15, 1, clip: 0));
        var pieces = Finished(Recipe(5, 3, clip: 0));
        Assert.True(one.Steps >= 5, $"only {one.Steps} steps");
        Assert.Equal(one.Steps, pieces.Steps);
        Assert.Equal(one.Steps, pieces.TrainerSteps);
        Assert.Equal(one.Norms.Count, pieces.Norms.Count);
        for (int i = 0; i < one.Norms.Count; i++)
        {
            Assert.True(Math.Abs(one.Norms[i] - pieces.Norms[i]) <= 1e-5 * one.Norms[i], $"step {i + 1}: norm {pieces.Norms[i]:G8} against {one.Norms[i]:G8}");
        }
        double plain = Largest(pieces.Weights, one.Weights);
        Assert.True(plain < 1e-4, $"weights apart by {plain:E2} without the clip");   // float sums in another order (measured 1.8e-5)

        var clippedOne = Finished(Recipe(15, 1, clip: 0.05f));
        var clippedPieces = Finished(Recipe(5, 3, clip: 0.05f));
        Assert.All(clippedOne.Norms, n => Assert.True(n > 0.05));   // the clip acts on every step
        double apart = Largest(clippedPieces.Weights, clippedOne.Weights);
        Assert.True(apart < 1e-4, $"weights apart by {apart:E2} (relative, largest)");

        // Pieces stepped one at a time are a different run: the comparison can tell them apart.
        var each = Finished(Recipe(5, 1, clip: 0.05f));
        Assert.True(each.Steps > 2 * one.Steps);
        Assert.True(Largest(each.Weights, clippedOne.Weights) > 1e-3);
    }

    [Fact]
    public void Context_Once_Makes_The_Same_Steps_As_The_Default_Draw_With_The_Selector_And_A_Decay()
    {
        // Sequences of 9 anchors, at most 5 drawn from each, 3 pieces of 4 a step: the default cuts the draw into pieces
        // that split sequences (each piece making its sequences' contexts again); ContextOnce runs each drawn sequence's
        // anchors against one context, 4 at a time. The same anchors each step, with the path selector in the loss at
        // weight 1 and rows weighed by a decay: the same gradient norms and weights, to float summation order.
        BlockRunOptions Options(bool once) => new()
        {
            Tokens = 400, Anchors = 4, Accumulate = 3, PerSequence = 5, Warmup = 3, EvalEvery = 100_000, SaveEvery = 0,
            LearningRate = 1e-2, Clip = 0, SelectorCoefficient = 1.0, ContextOnce = once,
        };
        var pieces = Finished(Options(false), selector: true);
        var once = Finished(Options(true), selector: true);
        Assert.True(pieces.Steps >= 5, $"only {pieces.Steps} steps");
        Assert.Equal(pieces.Steps, once.Steps);
        Assert.Equal(pieces.Norms.Count, once.Norms.Count);
        for (int i = 0; i < pieces.Norms.Count; i++)
        {
            Assert.True(Math.Abs(pieces.Norms[i] - once.Norms[i]) <= 1e-5 * pieces.Norms[i], $"step {i + 1}: norm {once.Norms[i]:G8} against {pieces.Norms[i]:G8}");
        }
        double apart = Largest(once.Weights, pieces.Weights);
        Assert.True(apart < 1e-4, $"weights apart by {apart:E2}");
        Assert.Contains(BlockDrafterTrainer.SelectorProjection, once.Weights.Keys);

        // Whole sequences a step are a different run, which the comparison can tell apart; and the two modes are refused together.
        var whole = Finished(new BlockRunOptions
        {
            Tokens = 400, Anchors = 4, SequencesAStep = 1, Warmup = 3, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2, Clip = 0,
        }, selector: true);
        Assert.True(Largest(whole.Weights, pieces.Weights) > 1e-3);
        Assert.Throws<ArgumentException>(() => Finished(new BlockRunOptions { Tokens = 400, Anchors = 4, SequencesAStep = 1, ContextOnce = true }));
    }

    [Fact]
    public void Whole_Sequences_A_Step_Make_The_Same_Steps_As_Drawing_Those_Sequences_Whole()
    {
        // Sequences of 9 anchors. Two whole sequences a step, their anchors 4 at a time against one context each,
        // against today's draw taking all 9 anchors of each of two sequences into one piece of 18: the same anchors
        // each step, so the same gradient norms and weights (to float summation order).
        var drawn = Finished(new BlockRunOptions
        {
            Tokens = 400, Anchors = 18, PerSequence = 9, Warmup = 3, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2, Clip = 0,
        });
        var whole = Finished(new BlockRunOptions
        {
            Tokens = 400, Anchors = 4, SequencesAStep = 2, Warmup = 3, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2, Clip = 0,
        });
        Assert.True(drawn.Steps >= 5, $"only {drawn.Steps} steps");
        Assert.Equal(drawn.Steps, whole.Steps);
        for (int i = 0; i < drawn.Norms.Count; i++)
        {
            Assert.True(Math.Abs(drawn.Norms[i] - whole.Norms[i]) <= 1e-5 * drawn.Norms[i], $"step {i + 1}: norm {whole.Norms[i]:G8} against {drawn.Norms[i]:G8}");
        }
        double apart = Largest(whole.Weights, drawn.Weights);
        Assert.True(apart < 1e-4, $"weights apart by {apart:E2}");

        // One sequence a step is a different run: the comparison can tell them apart.
        var single = Finished(new BlockRunOptions
        {
            Tokens = 400, Anchors = 4, SequencesAStep = 1, Warmup = 3, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2, Clip = 0,
        });
        Assert.True(single.Steps > drawn.Steps);
        Assert.True(Largest(single.Weights, drawn.Weights) > 1e-3);
    }

    /// <summary>A producer over numbered records, as the CLI's: each record's sequence from its own index alone, and the
    /// cursor's records passed over first.</summary>
    private static Func<Random, BlockSequence?> RecordProducer(BlockDrafterTrainerTests.Setup s, BlockProducerCursor cursor, List<long> made, int records = 60)
    {
        int width = s.Ex.Taps.Length / s.Ex.Tokens.Length;
        return _ =>
        {
            while (cursor.Records < cursor.Skip && cursor.Records < records)
            {
                cursor.Records++;
            }
            while (cursor.Records < records)
            {
                long index = cursor.Records++;
                var r = BlockProducerCursor.RecordRandom(11, index);
                if (index % 5 == 3)
                {
                    continue;   // a record left out (a held-out prompt, one too long)
                }
                int length = 10 + r.Next(6);
                var tokens = Enumerable.Range(0, length).Select(_ => r.Next(10)).ToArray();
                var taps = Enumerable.Range(0, length * width).Select(_ => BitPattern.EncodeBf16((float)(r.NextDouble() * 2 - 1))).ToArray();
                made.Add(index);
                return new BlockSequence { Tokens = tokens, Taps = taps, Source = "text", Record = index }.WithAnchors(1, s.Policy.Block, r);
            }
            return null;
        };
    }

    [Fact]
    public void Kept_Points_Are_Scored_And_Written_To_Folders_Of_Their_Own_That_Later_Saves_Leave_Alone()
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: true, seed: 7);
        int width = s.Ex.Taps.Length / s.Ex.Tokens.Length;
        var o = new BlockRunOptions { Tokens = 400, Anchors = 4, SequencesAStep = 2, Warmup = 3, EvalEvery = 100_000, SaveEvery = 1, LearningRate = 1e-2, Clip = 0, KeepAtAnchors = [20, 60] };
        using var b = new CpuBackend();
        string dir = Temp();
        try
        {
            using var trainer = BlockDrafterTrainerTests.Trainer_(b, s);
            var cursor = new BlockProducerCursor();
            var stream = new BlockStream(1L << 30, width);
            var run = new BlockDrafterRun(trainer, stream, RecordProducer(s, cursor, []), [s.Ex], o, dir) { Cursor = cursor };
            Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(5)));
            Assert.True(stream.Drawn > 60);
            var first = BlockRunProgress.Read(Path.Combine(dir, "state-20"))!;
            var second = BlockRunProgress.Read(Path.Combine(dir, "state-60"))!;
            var last = BlockRunProgress.Read(Path.Combine(dir, "state"))!;
            Assert.InRange(first.Anchors, 20, 59);
            Assert.InRange(second.Anchors, 60, stream.Drawn);
            Assert.True(first.Step < second.Step && second.Step < last.Step, $"steps {first.Step}, {second.Step}, {last.Step}");
            Assert.True(File.Exists(Path.Combine(dir, "state-20", "drafter-state.bin")));
            // Each kept point was scored at its step.
            Assert.Contains(run.Evals, e => e.Step == first.Step);
            Assert.Contains(run.Evals, e => e.Step == second.Step);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void A_Finished_Run_Is_Extended_Only_When_Asked_And_Then_Carries_On_Its_Counts_And_Data()
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: true, seed: 7);
        int width = s.Ex.Taps.Length / s.Ex.Tokens.Length;
        BlockRunOptions Options(long tokens) => new() { Tokens = tokens, Anchors = 4, SequencesAStep = 2, Warmup = 3, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2, Clip = 0, ConstantRate = true };
        var o = Options(250);
        using var b = new CpuBackend();
        string dir = Temp();
        try
        {
            var made = new List<long>();
            BlockRunProgress saved;
            using (var trainer = BlockDrafterTrainerTests.Trainer_(b, s))
            {
                var cursor = new BlockProducerCursor();
                var run = new BlockDrafterRun(trainer, new BlockStream(1L << 30, width), RecordProducer(s, cursor, made), [s.Ex], o, dir) { Cursor = cursor };
                Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(5)));
                saved = BlockRunProgress.Read(Path.Combine(dir, "state"))!;
            }
            Assert.True(saved.Finished);
            var first = made.ToList();

            // Not asked: nothing carries on, and the log says so. Asked, but no larger budget: refused.
            var lines = new List<string>();
            Assert.Null(Amql.Cli.DrafterJob.ResumeFrom(saved, extend: false, 500, lines.Add));
            Assert.Contains(lines, l => l.Contains("start over"));
            Assert.Throws<ArgumentException>(() => Amql.Cli.DrafterJob.ResumeFrom(saved, extend: true, saved.Tokens));
            Assert.Throws<ArgumentException>(() => Amql.Cli.DrafterJob.ResumeFrom(null, extend: true, 500));
            var paused = saved with { Finished = false };
            Assert.Same(paused, Amql.Cli.DrafterJob.ResumeFrom(paused, extend: false, 100));

            // Asked, to a larger budget: the step, counts and data go on, and no record is made twice.
            var progress = Amql.Cli.DrafterJob.ResumeFrom(saved, extend: true, 500)!;
            var counts = new Amql.Cli.DrafterDataCounts();
            Amql.Cli.DrafterJob.CountsFrom(counts, progress);
            using (var trainer = BlockDrafterTrainerTests.Trainer_(b, s))
            {
                trainer.LoadState(Path.Combine(dir, "state"));
                var stream = new BlockStream(1L << 30, width);
                var cursor = new BlockProducerCursor();
                var run = new BlockDrafterRun(trainer, stream, RecordProducer(s, cursor, made), [s.Ex], Options(500), dir) { Cursor = cursor };
                run.Restore(progress);
                Assert.Equal(saved.Step, run.Step);
                Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(6)));
                Assert.True(run.Step > saved.Step);
                Assert.True(stream.Tokens >= 500);
                Assert.True(stream.Drawn > saved.Anchors);
            }
            var later = made.Skip(first.Count).ToList();
            Assert.NotEmpty(later);
            Assert.True(later.Min() > first.Max(), $"records made again: first sitting up to {first.Max()}, then from {later.Min()}");
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void A_Paused_Run_With_A_Cursor_Resumes_To_The_Same_Sequences_And_Steps_As_One_That_Ran_On()
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: true, seed: 7);
        int width = s.Ex.Taps.Length / s.Ex.Tokens.Length;
        var o = new BlockRunOptions { Tokens = 500, Anchors = 4, SequencesAStep = 2, Warmup = 3, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2, Clip = 0 };
        using var b = new CpuBackend();

        // Ran on: every record made once, in order.
        var onMade = new List<long>();
        Dictionary<string, float[]> onWeights;
        long onTokens;
        int onSteps;
        string onDir = Temp();
        try
        {
            using var trainer = BlockDrafterTrainerTests.Trainer_(b, s);
            var stream = new BlockStream(1L << 30, width);
            var cursor = new BlockProducerCursor();
            var run = new BlockDrafterRun(trainer, stream, RecordProducer(s, cursor, onMade), [s.Ex], o, onDir) { Cursor = cursor };
            Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(5)));
            (onWeights, onTokens, onSteps) = (trainer.Weights(), stream.Tokens, run.Step);
        }
        finally
        {
            Directory.Delete(onDir, true);
        }
        Assert.True(onSteps >= 8, $"only {onSteps} steps");
        Assert.Equal(onMade.Distinct().Count(), onMade.Count);

        (Dictionary<string, float[]> Weights, long Tokens, int Steps, List<long> Made, BlockRunProgress Saved) Resumed(bool keepPlace)
        {
            string dir = Temp();
            var made = new List<long>();
            try
            {
                using (var trainer = BlockDrafterTrainerTests.Trainer_(b, s))
                {
                    using var pause = new CancellationTokenSource();
                    int turns = 0;
                    var cursor = new BlockProducerCursor();
                    var run = new BlockDrafterRun(trainer, new BlockStream(1L << 30, width), RecordProducer(s, cursor, made), [s.Ex], o, dir)
                    {
                        Cursor = keepPlace ? cursor : null,
                        DeviceTurn = work =>
                        {
                            work();
                            if (++turns == 1 + 2 * 4)   // the first held-out score, then four steps of two sequences
                            {
                                pause.Cancel();
                            }
                        },
                    };
                    Assert.Equal(BlockRunEnd.Paused, run.Run(new Random(5), pause.Token));
                }
                var saved = BlockRunProgress.Read(Path.Combine(dir, "state"))!;
                using (var trainer = BlockDrafterTrainerTests.Trainer_(b, s))
                {
                    trainer.LoadState(Path.Combine(dir, "state"));
                    var stream = new BlockStream(1L << 30, width);
                    var cursor = new BlockProducerCursor();
                    var run = new BlockDrafterRun(trainer, stream, RecordProducer(s, cursor, made), [s.Ex], o, dir) { Cursor = keepPlace ? cursor : null };
                    run.Restore(saved);
                    Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(6)));
                    return (trainer.Weights(), stream.Tokens, run.Step, made, saved);
                }
            }
            finally
            {
                Directory.Delete(dir, true);
            }
        }

        var kept = Resumed(keepPlace: true);
        // The save rewound to the oldest sequence the stream still held: those are made again, and nothing else is.
        Assert.True(kept.Saved.Records is > 0);
        var firstSitting = kept.Made.TakeWhile((_, i) => i == 0 || kept.Made[i] > kept.Made[i - 1]).ToList();
        var secondSitting = kept.Made.Skip(firstSitting.Count).ToList();
        Assert.Equal(onMade.Where(r => r >= kept.Saved.Records).ToList(), secondSitting);
        Assert.Equal(onSteps, kept.Steps);
        Assert.Equal(onTokens, kept.Tokens);
        double apart = Largest(kept.Weights, onWeights);
        Assert.True(apart < 1e-5, $"weights apart by {apart:E2}");

        // Without a cursor the walk starts over: records already trained come back, and the run ends elsewhere.
        var over = Resumed(keepPlace: false);
        Assert.Null(over.Saved.Records);
        Assert.Contains(0L, over.Made.Skip(1));
        Assert.True(Largest(over.Weights, onWeights) > 1e-3);
    }

    [Fact]
    public void A_Resume_Leaves_Out_A_Torn_Last_Line_Of_The_Scores_And_Carries_On()
    {
        var s = BlockDrafterTrainerTests.Setup_(gated: true, seed: 3);
        int width = s.Ex.Taps.Length / s.Ex.Tokens.Length;
        string dir = Temp();
        try
        {
            using var b = new CpuBackend();
            using (var trainer = BlockDrafterTrainerTests.Trainer_(b, s))
            {
                using var pause = new CancellationTokenSource();
                int turns = 0;
                var run = new BlockDrafterRun(trainer, new BlockStream(1L << 30, width), Producer(s), [s.Ex], Quiet, dir)
                {
                    DeviceTurn = work =>
                    {
                        work();
                        if (++turns == 3)
                        {
                            pause.Cancel();
                        }
                    },
                };
                Assert.Equal(BlockRunEnd.Paused, run.Run(new Random(1), pause.Token));
            }
            string evals = Path.Combine(dir, "evals.jsonl");
            File.AppendAllText(evals, "{\"Tokens\":12,\"Anch");   // a stop mid-write
            using (var trainer = BlockDrafterTrainerTests.Trainer_(b, s))
            {
                trainer.LoadState(Path.Combine(dir, "state"));
                var run = new BlockDrafterRun(trainer, new BlockStream(1L << 30, width), Producer(s), [s.Ex], Quiet, dir);
                run.Restore(BlockRunProgress.Read(Path.Combine(dir, "state"))!);
                Assert.Single(run.Evals);
                Assert.Equal(BlockRunEnd.Finished, run.Run(new Random(2)));
            }
            var lines = File.ReadAllLines(evals);
            Assert.Equal(2, lines.Length);   // the start and the end, each a whole line
            Assert.All(lines, l => JsonSerializer.Deserialize<BlockEval>(l));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void The_Learning_Rate_Warms_Up_Straight_Then_Follows_A_Cosine_To_A_Tenth()
    {
        var o = new BlockRunOptions { LearningRate = 6e-4, Warmup = 4 };
        Assert.Equal(1.5e-4, o.RateAt(1, 0), 12);
        Assert.Equal(4.5e-4, o.RateAt(3, 0.9), 12);         // warm-up counts steps, whatever the progress
        Assert.Equal(6e-4, o.RateAt(4, 0), 12);
        Assert.Equal(6e-4, o.RateAt(5, 0), 12);             // the cosine's top
        Assert.Equal(6e-4 * (0.1 + 0.45), o.RateAt(50, 0.5), 12);
        Assert.Equal(6e-4 * (0.1 + 0.45 * (1 + Math.Cos(Math.PI * 0.25))), o.RateAt(50, 0.25), 12);
        Assert.Equal(6e-5, o.RateAt(50, 1), 12);            // the floor, a tenth
        Assert.Equal(6e-5, o.RateAt(50, 1.4), 12);          // and held there past the schedule
        var constant = new BlockRunOptions { LearningRate = 6e-4, Warmup = 4, ConstantRate = true };
        Assert.Equal(3e-4, constant.RateAt(2, 0.7), 12);
        Assert.Equal(6e-4, constant.RateAt(9, 0.7), 12);
        Assert.Equal(6e-4, new BlockRunOptions { LearningRate = 6e-4, Warmup = 0 }.RateAt(1, 0), 12);
    }

    [Fact]
    public void A_Step_Is_Cut_Into_Pieces_Of_Its_Size_Keeping_Every_Anchor_In_Order()
    {
        BlockExample Ex(params int[] anchors) => new() { Tokens = new int[20], Taps = [], Anchors = anchors };
        var pieces = BlockDrafterRun.Pieces([Ex(1, 2, 3, 4), Ex(5, 6, 7), Ex(8, 9)], 4);
        Assert.Equal([4, 4, 1], pieces.Select(p => p.Sum(e => e.Anchors.Length)));
        Assert.Equal(Enumerable.Range(1, 9), pieces.SelectMany(p => p.SelectMany(e => e.Anchors)));
        Assert.Equal(2, pieces[1].Count);   // 5 6 7 and 8
        Assert.Single(BlockDrafterRun.Pieces([Ex(1, 2)], 4));
        Assert.Empty(BlockDrafterRun.Pieces([], 4));
    }

    [Fact]
    public void The_Moment_Decays_Reach_The_Optimiser()
    {
        var fallback = Finished(new BlockRunOptions { Tokens = 200, Anchors = 8, PerSequence = 4, Warmup = 1, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2 });
        BlockRunOptions With(float beta1, float beta2) => new()
        {
            Tokens = 200, Anchors = 8, PerSequence = 4, Warmup = 1, EvalEvery = 100_000, SaveEvery = 0, LearningRate = 1e-2, Beta1 = beta1, Beta2 = beta2,
        };
        Assert.Equal(0, Largest(Finished(With(0.9f, 0.95f)).Weights, fallback.Weights));   // the defaults are 0.9 and 0.95
        Assert.True(Largest(Finished(With(0.9f, 0.999f)).Weights, fallback.Weights) > 1e-4);
        Assert.True(Largest(Finished(With(0.5f, 0.95f)).Weights, fallback.Weights) > 1e-4);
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
