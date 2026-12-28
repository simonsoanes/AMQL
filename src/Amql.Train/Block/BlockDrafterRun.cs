using System.Diagnostics;
using System.Text.Json;

namespace Amql.Train.Block;

/// <summary>Settings of a streamed block drafter training run (<see cref="BlockDrafterRun"/>).</summary>
public sealed class BlockRunOptions
{
    /// <summary>Stop making sequences once this many tokens have been made; training then uses up what is waiting.</summary>
    public long Tokens { get; init; } = 5_000_000;

    /// <summary>Anchors a step (the memory plan's choice, or less).</summary>
    public int Anchors { get; init; } = 128;

    /// <summary>At most this many of a step's anchors from one sequence.</summary>
    public int PerSequence { get; init; } = 32;

    public double LearningRate { get; init; } = 3e-4;
    public int Warmup { get; init; } = 200;

    /// <summary>The tokens the cosine decay runs over; 0 is <see cref="Tokens"/>. A larger figure stops a run part
    /// way down another run's schedule, to compare the two at the same point.</summary>
    public long ScheduleTokens { get; init; }

    /// <summary>Hold the learning rate after warm-up instead of decaying it.</summary>
    public bool ConstantRate { get; init; }

    /// <summary>Make sequences while fewer than this many steps' anchors are waiting.</summary>
    public int AheadSteps { get; init; } = 4;

    /// <summary>Score the held-out set every this many tokens made.</summary>
    public long EvalEvery { get; init; } = 250_000;

    /// <summary>Write the drafter's state every this many steps (0: only at the end).</summary>
    public int SaveEvery { get; init; } = 1000;

    public float Clip { get; init; } = 1f;

    /// <summary>The path selector's share of the loss once ramped (a drafter with a pair table).</summary>
    public double SelectorCoefficient { get; init; } = 1.0;

    /// <summary>The share of the run (of its token schedule) before the selector's loss starts, then the share it
    /// takes to ramp linearly to <see cref="SelectorCoefficient"/> (SpecForge's selector warm-up and ramp).</summary>
    public double SelectorWarmup { get; init; }

    public double SelectorRamp { get; init; }

    /// <summary>The selector's share at <paramref name="progress"/> (0 to 1) of the run.</summary>
    public double SelectorWeightAt(double progress) =>
        progress < SelectorWarmup ? 0
        : SelectorRamp > 0 && progress < SelectorWarmup + SelectorRamp ? SelectorCoefficient * (progress - SelectorWarmup) / SelectorRamp
        : SelectorCoefficient;
}

/// <summary>One scoring of the held-out set.</summary>
public sealed record BlockEval(long Tokens, long Anchors, int Step, double Loss, double KeptABlock, double[] RowHeld, double Seconds,
    Dictionary<string, long> TokensBySource);

/// <summary>
/// Trains a block drafter from sequences made as it goes (docs/block-drafter-generation.md 4.1): the
/// producer fills a <see cref="BlockStream"/> while fewer than a few steps' anchors wait, and each step
/// draws its anchors, each once. The learning rate warms up, then follows a cosine to a tenth over the
/// token budget. The held-out set (greedy replies never in the stream) is
/// scored at the start, every <see cref="BlockRunOptions.EvalEvery"/> tokens and at the end, against the
/// tokens made so far: the curve the design's step 3 asks for.
/// </summary>
public sealed class BlockDrafterRun(BlockDrafterTrainer trainer, BlockStream stream, Func<Random, BlockSequence?> produce,
    IReadOnlyList<BlockExample> heldOut, BlockRunOptions o, string folder, Action<string>? log = null)
{
    public List<BlockEval> Evals { get; } = [];

    public int Step { get; private set; }

    public BlockEval Evaluate(double seconds)
    {
        double loss = 0;
        long kept = 0, blocks = 0;
        int block = trainer.Block;
        var held = new long[block];
        foreach (var ex in heldOut)
        {
            var (l, k) = trainer.Evaluate(ex);
            loss += l;
            kept += k.Sum();
            blocks += k.Length;
            foreach (int x in k)
            {
                held[x]++;
            }
        }
        // Row j held: the share of blocks whose first j drafts were all kept.
        var rows = Enumerable.Range(1, block - 1).Select(j => (double)held.Skip(j).Sum() / Math.Max(1, blocks)).ToArray();
        var e = new BlockEval(stream.Tokens, stream.Drawn, Step, loss / Math.Max(1, heldOut.Count), (double)kept / Math.Max(1, blocks), rows, seconds,
            new Dictionary<string, long>(stream.TokensBySource));
        Evals.Add(e);
        File.AppendAllText(Path.Combine(folder, "evals.jsonl"), JsonSerializer.Serialize(e) + "\n");
        log?.Invoke($"eval: {e.Tokens:N0} tokens made, {e.Anchors:N0} anchors trained, step {e.Step}: loss {e.Loss:F3}, " +
                    $"{e.KeptABlock:F2} drafts kept a block [{string.Join(" ", rows.Select(r => $"{100 * r:F0}"))}]");
        return e;
    }

    public void Run(Random rng, CancellationToken cancel = default)
    {
        Directory.CreateDirectory(folder);
        var watch = Stopwatch.StartNew();
        long nextEval = o.EvalEvery;
        double running = double.NaN;
        bool producing = true;
        Evaluate(0);
        while (!cancel.IsCancellationRequested)
        {
            while (producing && stream.Waiting < (long)o.AheadSteps * o.Anchors && !cancel.IsCancellationRequested)
            {
                if (stream.Tokens >= o.Tokens)
                {
                    producing = false;
                    break;
                }
                if (produce(rng) is { } s)
                {
                    stream.Add(s);
                }
            }
            var examples = stream.Draw(o.Anchors, o.PerSequence);
            int anchors = examples.Sum(e => e.Anchors.Length);
            if (anchors == 0)
            {
                break;
            }
            double progress = Math.Min(1.0, (double)stream.Tokens / Math.Max(1, o.ScheduleTokens > 0 ? o.ScheduleTokens : o.Tokens));
            trainer.SelectorWeight = o.SelectorWeightAt(progress);
            double loss = 0;
            foreach (var ex in examples)
            {
                // Each example's loss is its own mean; a step's is the anchors' mean.
                float share = (float)ex.Anchors.Length / anchors;
                loss += share * trainer.Run(ex, backward: true, scale: share);
            }
            Step++;
            // The cosine follows the share of the token budget made (prompt tokens make no anchors, so steps
            // cannot be counted ahead); the last few steps, after making stops, run at the tenth.
            progress = Math.Min(1.0, (double)stream.Tokens / Math.Max(1, o.ScheduleTokens > 0 ? o.ScheduleTokens : o.Tokens));
            double rate = Step <= o.Warmup ? o.LearningRate * Step / o.Warmup
                : o.ConstantRate ? o.LearningRate
                : o.LearningRate * (0.1 + 0.9 * 0.5 * (1 + Math.Cos(Math.PI * progress)));
            trainer.Update((float)rate, o.Clip);
            running = double.IsNaN(running) ? loss : 0.98 * running + 0.02 * loss;
            if (Step % 50 == 0)
            {
                log?.Invoke($"step {Step}: loss {running:F3}, lr {rate:E2}, {stream.Tokens:N0} tokens made ({string.Join(", ", stream.TokensBySource.Select(kv => $"{kv.Key} {kv.Value:N0}"))}), " +
                            $"{stream.Drawn:N0} anchors trained, {stream.Waiting:N0} waiting, {stream.Bytes / 1e9:F2} GB held, {watch.Elapsed.TotalMinutes:F1} min");
            }
            if (stream.Tokens >= nextEval)
            {
                Evaluate(watch.Elapsed.TotalSeconds);
                nextEval += o.EvalEvery;
            }
            if (o.SaveEvery > 0 && Step % o.SaveEvery == 0)
            {
                trainer.SaveState(Path.Combine(folder, "state"));
            }
        }
        Evaluate(watch.Elapsed.TotalSeconds);
        trainer.SaveState(Path.Combine(folder, "state"));
    }
}
