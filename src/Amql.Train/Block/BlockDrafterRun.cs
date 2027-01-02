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

    /// <summary>The learning rate of optimiser step <paramref name="step"/> (from 1) at <paramref name="progress"/>, the
    /// share of the schedule's tokens made: a straight warm-up to <see cref="LearningRate"/> over <see cref="Warmup"/>
    /// steps, then a cosine from it down to a tenth of it at progress 1 (held there after), or held at it under
    /// <see cref="ConstantRate"/>.</summary>
    public double RateAt(int step, double progress) =>
        step <= Warmup ? LearningRate * step / Math.Max(1, Warmup)
        : ConstantRate ? LearningRate
        : LearningRate * (0.1 + 0.9 * 0.5 * (1 + Math.Cos(Math.PI * Math.Clamp(progress, 0, 1))));

    /// <summary>Make sequences while fewer than this many steps' anchors are waiting.</summary>
    public int AheadSteps { get; init; } = 4;

    /// <summary>Score the held-out set every this many tokens made.</summary>
    public long EvalEvery { get; init; } = 250_000;

    /// <summary>Anchor counts at which the run scores the held-out set and writes its state to a folder of its own,
    /// <c>state-{anchors}</c> (the first step boundary at or past each), which no later save writes over. Empty: none.</summary>
    public IReadOnlyList<long> KeepAtAnchors { get; init; } = [];

    /// <summary>Write the drafter's state every this many steps (0: only at the end).</summary>
    public int SaveEvery { get; init; } = 1000;

    public float Clip { get; init; } = 1f;

    /// <summary>Pieces of <see cref="Anchors"/> a step: their gradients add up and the optimiser steps once, so a step
    /// trains <see cref="Accumulate"/> × <see cref="Anchors"/> anchors in the memory of one piece. The warm-up, the
    /// cosine and the clip count optimiser steps, not pieces.</summary>
    public int Accumulate { get; init; } = 1;

    /// <summary>When above 0, a step is this many whole sequences with every anchor each has (every anchor the anchor
    /// share kept when the sequence was made: this does not by itself mean a share of 1), in place of
    /// <see cref="Anchors"/> × <see cref="Accumulate"/> drawn across sequences: each sequence's context is made once
    /// and its anchors run against it <see cref="Anchors"/> at a time (<see cref="BlockDrafterTrainer.RunSequence"/>).
    /// <see cref="PerSequence"/> and <see cref="Accumulate"/> do not apply. It trains poorly: a step's anchors come from
    /// so few sequences, and neighbouring anchors of one sequence so alike, that a drafter learns far less per anchor
    /// (2026-12-31: 0.23 drafts kept a block at 95K anchors against 0.40 for the draw across sequences on the same data).
    /// <see cref="ContextOnce"/> keeps the draw across sequences and still makes each drawn sequence's context once.</summary>
    public int SequencesAStep { get; init; }

    /// <summary>The step's anchors drawn across sequences as by default (<see cref="Anchors"/> × <see cref="Accumulate"/>,
    /// at most <see cref="PerSequence"/> from a sequence), then each drawn sequence's anchors run against one context,
    /// <see cref="Anchors"/> at a time (<see cref="BlockDrafterTrainer.RunSequence"/>), in place of cutting the draw into
    /// pieces of <see cref="Anchors"/> that each make their sequences' contexts again. The same anchors, losses and
    /// gradients as the default step (to float summation order); not with <see cref="SequencesAStep"/>.</summary>
    public bool ContextOnce { get; init; }

    /// <summary>AdamW's moment decays (<see cref="BlockDrafterTrainer.Update"/>).</summary>
    public float Beta1 { get; init; } = 0.9f;
    public float Beta2 { get; init; } = 0.95f;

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

/// <summary>One scoring of the held-out set. <see cref="RowHeld"/>[j] is the share of blocks whose first j + 1 drafts
/// were all kept; <see cref="RowConditional"/>[j] the share of those that kept draft j + 1 among the blocks that kept
/// the first j (row 1's is its plain rate): whether later rows follow once earlier ones are right.
/// <see cref="TrainerAnchorsPerSecond"/> and <see cref="MakingTokensPerSecond"/> are each over the time spent on that
/// side alone, since the run's start or resume.</summary>
public sealed record BlockEval(long Tokens, long Anchors, int Step, double Loss, double KeptABlock, double[] RowHeld, double Seconds,
    Dictionary<string, long> TokensBySource)
{
    public double[] RowConditional { get; init; } = [];
    public double TrainerAnchorsPerSecond { get; init; }
    public double MakingTokensPerSecond { get; init; }

    /// <summary>The selector's held-out loss, apart from <see cref="Loss"/> (the drafter's own) and before its weight;
    /// 0 without a selector, and 0 while its weight is 0 (the warm-up), when it is not computed. Saves from before it was kept apart have Loss with the selector's term in it at the
    /// weight it then stood at.</summary>
    public double SelectorLoss { get; init; }

    /// <summary>The share of held-out rows whose target was among the head's top k, the rows the selector learns from
    /// (0 without a selector).</summary>
    public double SelectorInTop { get; init; }
}

/// <summary>Where a run stood at its last save, beside the trainer's state (<c>progress.json</c>): enough to carry on
/// the token schedule, the held-out scoring and the counts after a pause or a restart.</summary>
public sealed record BlockRunProgress(int Step, long Sequences, long Tokens, long Anchors, long Dropped, long NextEval,
    Dictionary<string, long> TokensBySource, double Seconds, bool Finished)
{
    public const string File = "progress.json";

    /// <summary>The progress a save is about to stand for, written before its state and renamed to <see cref="File"/>
    /// after it (the online run's save): a stop between the two leaves it beside a state of the same step.</summary>
    public const string Pending = "progress.pending.json";

    /// <summary>The producer's place in its data (<see cref="BlockProducerCursor"/>): records to pass over on a resume.
    /// Null in a save made without a cursor, or before cursors were kept: such a resume walks the data from its start.</summary>
    public long? Records { get; init; }

    public static BlockRunProgress? Read(string folder, string name = File)
    {
        string path = Path.Combine(folder, name);
        return System.IO.File.Exists(path) ? JsonSerializer.Deserialize<BlockRunProgress>(System.IO.File.ReadAllText(path)) : null;
    }

    public void Write(string folder, string name = File)
    {
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, name);
        using (var stream = System.IO.File.Create(path + ".new"))
        {
            JsonSerializer.Serialize(stream, this);
            stream.Flush(flushToDisk: true);   // on the disk before the rename
        }
        System.IO.File.Move(path + ".new", path, overwrite: true);
    }
}

/// <summary>How <see cref="BlockDrafterRun.Run"/> ended.</summary>
public enum BlockRunEnd
{
    /// <summary>The token budget made and used up; the last state and a final score written.</summary>
    Finished,

    /// <summary>Paused: the state and progress written at a step boundary, to resume from.</summary>
    Paused,

    /// <summary>Stopped: nothing written past the last save.</summary>
    Stopped,
}

/// <summary>
/// Trains a block drafter from sequences made as it goes (docs/block-drafter-generation.md 4.1): the
/// producer fills a <see cref="BlockStream"/> while fewer than a few steps' anchors wait, and each step
/// draws its anchors, each once. The learning rate warms up, then follows a cosine to a tenth over the
/// token budget. The held-out set (greedy replies never in the stream) is
/// scored at the start, every <see cref="BlockRunOptions.EvalEvery"/> tokens and at the end, against the
/// tokens made so far: the curve the design's step 3 asks for. The state is written to <c>state/</c> with
/// <see cref="BlockRunProgress"/> beside it, so a run resumes where its last save left it (<see cref="Restore"/>).
/// </summary>
public sealed class BlockDrafterRun(BlockDrafterTrainer trainer, BlockStream stream, Func<Random, BlockSequence?> produce,
    IReadOnlyList<BlockExample> heldOut, BlockRunOptions o, string folder, Action<string>? log = null)
{
    private long _nextEval = o.EvalEvery;
    private long _keptThrough;
    private double _before;   // seconds of earlier sittings (a resumed run)
    private bool _resumed;
    private readonly Stopwatch _making = new(), _training = new();
    private long _madeHere, _trainedHere;

    public List<BlockEval> Evals { get; } = [];

    /// <summary>Runs before each optimiser step, the step's gradients collected (for tests).</summary>
    internal Action? BeforeUpdate { get; init; }

    /// <summary><paramref name="examples"/> cut into pieces of exactly <paramref name="size"/> anchors (the last one
    /// less), an example split across two pieces where it straddles them: the same anchors in the same order.</summary>
    internal static List<List<BlockExample>> Pieces(List<BlockExample> examples, int size)
    {
        var pieces = new List<List<BlockExample>>();
        var piece = new List<BlockExample>();
        int room = size;
        foreach (var ex in examples)
        {
            int at = 0;
            while (at < ex.Anchors.Length)
            {
                int n = Math.Min(room, ex.Anchors.Length - at);
                piece.Add(at == 0 && n == ex.Anchors.Length ? ex : new BlockExample
                {
                    Tokens = ex.Tokens, Taps = ex.Taps, Anchors = ex.Anchors[at..(at + n)], Predicted = ex.Predicted, Hidden = ex.Hidden,
                });
                at += n;
                room -= n;
                if (room == 0)
                {
                    pieces.Add(piece);
                    piece = [];
                    room = size;
                }
            }
        }
        if (piece.Count > 0)
        {
            pieces.Add(piece);
        }
        return pieces;
    }

    public int Step { get; private set; }

    /// <summary>Runs the trainer's device work (a step, a held-out example); a server makes each a guest turn of the
    /// engine it serves from, so requests go first. Null runs it in place.</summary>
    public Action<Action>? DeviceTurn { get; init; }

    /// <summary>The producer's place in its data (<see cref="BlockProducerCursor"/>): kept in each save, and on a resume
    /// the producer passes over the records already made into sequences before making more. The sequences the stream
    /// held at the save are made again (their tokens are taken off the saved counts). Made by whole sequences
    /// (<see cref="BlockRunOptions.SequencesAStep"/>) a resumed run then makes the same steps as one that ran on. Drawn
    /// by anchors it is close, not the same: the anchors already drawn from a sequence held at the save are drawn
    /// again, and a newer sequence whose anchors were all drawn (gone from the stream while an older one was still
    /// held) is made and trained again with its tokens counted twice. Passing over the records reads each one through
    /// the producer's sampler, so a Hub dataset reads its row groups again. Null keeps no place: a resume starts the
    /// data's walk over.</summary>
    public BlockProducerCursor? Cursor { get; init; }

    /// <summary>Tokens made and anchors trained in this sitting, and the seconds each side took alone.</summary>
    public (long Tokens, double Seconds) Making => (_madeHere, _making.Elapsed.TotalSeconds);
    public (long Anchors, double Seconds) Training => (_trainedHere, _training.Elapsed.TotalSeconds);

    public string StateFolder => Path.Combine(folder, "state");

    private void Turn(Action work)
    {
        if (DeviceTurn is { } turn)
        {
            turn(work);
        }
        else
        {
            work();
        }
    }

    /// <summary>Carries on from a save: the trainer's state is loaded by the caller (<see cref="BlockDrafterTrainer.LoadState"/>),
    /// this restores the step, the counts and where the next held-out score falls.</summary>
    public void Restore(BlockRunProgress p)
    {
        Step = p.Step;
        stream.Restore(p.Sequences, p.Tokens, p.Anchors, p.Dropped, p.TokensBySource);
        if (Cursor is { } cursor)
        {
            cursor.Skip = p.Records ?? 0;
            log?.Invoke(p.Records is { } r
                ? $"resume:     the data carries on after its first {r:N0} records (read again to pass over them: a Hub dataset reads those row groups again)"
                : "resume:     the save keeps no place in the data: its walk starts over, and records already trained come back");
        }
        _nextEval = p.NextEval;
        _keptThrough = p.Anchors;   // points already passed are not kept again
        _before = p.Seconds;
        _resumed = true;
        string evals = Path.Combine(folder, "evals.jsonl");
        if (File.Exists(evals))
        {
            // A torn line (a stop mid-write) is left out, as the routes' reader does, and the file rewritten without it
            // so the next score starts a line of its own.
            bool torn = false;
            foreach (var line in File.ReadAllLines(evals).Where(l => l.Length > 0))
            {
                try
                {
                    Evals.Add(JsonSerializer.Deserialize<BlockEval>(line)!);
                }
                catch (JsonException)
                {
                    torn = true;
                }
            }
            if (torn)
            {
                log?.Invoke("resume:     a torn line in evals.jsonl left out");
                File.WriteAllLines(evals, Evals.Select(e => JsonSerializer.Serialize(e)));
            }
        }
    }

    /// <summary>The held-out figures an eval reports, as <see cref="Score"/> gives them.</summary>
    public sealed record HeldOutScore(double Loss, double SelectorLoss, double KeptABlock, double[] Rows, double[] Conditional, double SelectorInTop, long SelectorRowsSeen);

    /// <summary>The trainer's loss and drafts kept over <paramref name="heldOut"/>, forward only: what an eval reports
    /// and <c>drafter score --state</c> prints. <paramref name="turn"/> runs each sequence's pass (a run's turn on the
    /// device beside the engine); null runs it directly.</summary>
    public static HeldOutScore Score(BlockDrafterTrainer trainer, IReadOnlyList<BlockExample> heldOut, Action<Action>? turn = null)
    {
        double loss = 0, selector = 0;
        long kept = 0, blocks = 0;
        int block = trainer.Block;
        var held = new long[block];
        trainer.SelectorRowsSeen = 0;
        trainer.SelectorRowsInTop = 0;
        foreach (var ex in heldOut)
        {
            void Pass()
            {
                var (l, sl, k) = trainer.Evaluate(ex);
                loss += l;
                selector += sl;
                kept += k.Sum();
                blocks += k.Length;
                foreach (int x in k)
                {
                    held[x]++;
                }
            }
            if (turn is null)
            {
                Pass();
            }
            else
            {
                turn(Pass);
            }
        }
        var (rows, conditional) = Rates(held, block);
        return new HeldOutScore(loss / Math.Max(1, heldOut.Count), selector / Math.Max(1, heldOut.Count), (double)kept / Math.Max(1, blocks), rows, conditional,
            trainer.SelectorRowsSeen > 0 ? (double)trainer.SelectorRowsInTop / trainer.SelectorRowsSeen : 0, trainer.SelectorRowsSeen);
    }

    public BlockEval Evaluate(double seconds)
    {
        var score = Score(trainer, heldOut, Turn);
        var (rows, conditional) = (score.Rows, score.Conditional);
        var e = new BlockEval(stream.Tokens, stream.Drawn, Step, score.Loss, score.KeptABlock, rows, seconds,
            new Dictionary<string, long>(stream.TokensBySource))
        {
            RowConditional = conditional,
            TrainerAnchorsPerSecond = _training.Elapsed.TotalSeconds > 0 ? _trainedHere / _training.Elapsed.TotalSeconds : 0,
            MakingTokensPerSecond = _making.Elapsed.TotalSeconds > 0 ? _madeHere / _making.Elapsed.TotalSeconds : 0,
            SelectorLoss = score.SelectorLoss,
            SelectorInTop = score.SelectorInTop,
        };
        Evals.Add(e);
        File.AppendAllText(Path.Combine(folder, "evals.jsonl"), JsonSerializer.Serialize(e) + "\n");
        log?.Invoke($"eval: {e.Tokens:N0} tokens made, {e.Anchors:N0} anchors trained, step {e.Step}: loss {e.Loss:F3}{(e.SelectorLoss > 0 ? $" (selector {e.SelectorLoss:F3} apart)" : "")}, " +
                    $"{e.KeptABlock:F2} drafts kept a block [{string.Join(" ", rows.Select(r => $"{100 * r:F0}"))}], " +
                    $"given the row before [{string.Join(" ", conditional.Select(r => $"{100 * r:F0}"))}]" +
                    (trainer.SelectorRowsSeen > 0 ? $"; target in the head's top {trainer.TopK} in {e.SelectorInTop:P1} of rows" : ""));
        return e;
    }

    /// <summary>From a count of blocks by drafts kept (<paramref name="held"/>[k]: blocks that kept exactly k), the
    /// share of blocks whose first j drafts were all kept (j = 1 … block − 1), and each row's rate given the row
    /// before it was kept (0 where no block reached it).</summary>
    public static (double[] Held, double[] Conditional) Rates(IReadOnlyList<long> held, int block)
    {
        long blocks = held.Sum();
        var reached = Enumerable.Range(0, block).Select(j => held.Skip(j).Sum()).ToArray();   // blocks that kept at least j
        var rows = Enumerable.Range(1, block - 1).Select(j => (double)reached[j] / Math.Max(1, blocks)).ToArray();
        var conditional = Enumerable.Range(1, block - 1).Select(j => reached[j - 1] > 0 ? (double)reached[j] / reached[j - 1] : 0).ToArray();
        return (rows, conditional);
    }

    private void Save(bool finished, double seconds, string? to = null)
    {
        to ??= StateFolder;
        trainer.SaveState(to);
        long sequences = stream.Sequences, tokens = stream.Tokens;
        var bySource = new Dictionary<string, long>(stream.TokensBySource);
        long? records = null;
        if (Cursor is { } cursor)
        {
            // Rewound to the oldest sequence still held: it and those after it are made again on a resume.
            var held = stream.HeldSince();
            records = held.Record >= 0 ? held.Record : cursor.Records;
            if (held.Record >= 0)
            {
                sequences -= held.Sequences;
                tokens -= held.Tokens;
                foreach (var (k, v) in held.TokensBySource)
                {
                    bySource[k] -= v;
                }
            }
        }
        new BlockRunProgress(Step, sequences, tokens, stream.Drawn, stream.Dropped, _nextEval, bySource, seconds, finished) { Records = records }
            .Write(to);
    }

    /// <summary>Trains until the budget is used up, <paramref name="pause"/> (the state written at a step boundary) or
    /// <paramref name="stop"/> (nothing more written).</summary>
    public BlockRunEnd Run(Random rng, CancellationToken pause = default, CancellationToken stop = default)
    {
        if (o.ContextOnce && o.SequencesAStep > 0)
        {
            throw new ArgumentException("ContextOnce draws across sequences; SequencesAStep takes whole ones: not both");
        }
        Directory.CreateDirectory(folder);
        var watch = Stopwatch.StartNew();
        double Seconds() => _before + watch.Elapsed.TotalSeconds;
        double running = double.NaN;
        bool producing = true;
        if (!_resumed)
        {
            Evaluate(0);
        }
        while (true)
        {
            if (stop.IsCancellationRequested)
            {
                return BlockRunEnd.Stopped;
            }
            if (pause.IsCancellationRequested)
            {
                Save(finished: false, Seconds());
                return BlockRunEnd.Paused;
            }
            bool whole = o.SequencesAStep > 0;
            bool Short() => whole ? stream.Held < o.AheadSteps * o.SequencesAStep : stream.Waiting < (long)o.AheadSteps * o.Anchors * Math.Max(1, o.Accumulate);
            while (producing && Short() && !pause.IsCancellationRequested && !stop.IsCancellationRequested)
            {
                if (stream.Tokens >= o.Tokens)
                {
                    producing = false;
                    break;
                }
                _making.Start();
                var s = produce(rng);
                _making.Stop();
                if (s is not null)
                {
                    stream.Add(s);
                    _madeHere += s.Tokens.Length;
                    if (stream.Bytes >= stream.LimitBytes * 3 / 4)
                    {
                        break;   // enough waiting for the buffer: making more would drop the oldest undrawn
                    }
                }
                else if (stop.IsCancellationRequested || pause.IsCancellationRequested)
                {
                    break;
                }
                else
                {
                    producing = false;   // the data has run out
                }
            }
            if (stop.IsCancellationRequested || pause.IsCancellationRequested)
            {
                continue;
            }
            // The step's anchors drawn as one piece of their size would be, then cut into pieces that each fit; or, by
            // whole sequences, a sequence a piece (its anchors run in chunks against its context).
            // With ContextOnce, the default draw with a drawn sequence a piece (Draw takes at most one example a sequence).
            bool bySequence = whole || o.ContextOnce;
            var pieces = whole
                ? stream.DrawSequences(o.SequencesAStep).Select(ex => new List<BlockExample> { ex }).ToList()
                : o.ContextOnce
                    ? stream.Draw(o.Anchors * Math.Max(1, o.Accumulate), o.PerSequence).Select(ex => new List<BlockExample> { ex }).ToList()
                    : Pieces(stream.Draw(o.Anchors * Math.Max(1, o.Accumulate), o.PerSequence), o.Anchors);
            int anchors = pieces.Sum(p => p.Sum(e => e.Anchors.Length));
            if (anchors == 0)
            {
                break;
            }
            double progress = Math.Min(1.0, (double)stream.Tokens / Math.Max(1, o.ScheduleTokens > 0 ? o.ScheduleTokens : o.Tokens));
            trainer.SelectorWeight = o.SelectorWeightAt(progress);
            double loss = 0;
            int step = Step + 1;
            double rate = o.RateAt(step, progress);
            _training.Start();
            // A device turn a piece (a server's requests go between them), the optimiser's step in the last piece's.
            for (int k = 0; k < pieces.Count; k++)
            {
                var piece = pieces[k];
                bool last = k == pieces.Count - 1;
                Turn(() =>
                {
                    foreach (var ex in piece)
                    {
                        // Each example's loss is its own mean; a step's is the mean over all its pieces' anchors.
                        float share = (float)ex.Anchors.Length / anchors;
                        loss += share * (bySequence ? trainer.RunSequence(ex, o.Anchors, share) : trainer.Run(ex, backward: true, scale: share));
                    }
                    if (last)
                    {
                        BeforeUpdate?.Invoke();
                        // The cosine follows the share of the token budget made (prompt tokens make no anchors, so
                        // steps cannot be counted ahead); the last few steps, after making stops, run at the tenth.
                        trainer.Update((float)rate, o.Clip, o.Beta1, o.Beta2);
                    }
                });
            }
            _training.Stop();
            _trainedHere += anchors;
            Step = step;
            running = double.IsNaN(running) ? loss : 0.98 * running + 0.02 * loss;
            if (Step % 50 == 0)
            {
                log?.Invoke($"step {Step}: loss {running:F3}, lr {rate:E2}, {stream.Tokens:N0} tokens made ({string.Join(", ", stream.TokensBySource.Select(kv => $"{kv.Key} {kv.Value:N0}"))}), " +
                            $"{stream.Drawn:N0} anchors trained, {stream.Waiting:N0} waiting, {stream.Bytes / 1e9:F2} GB held, {Seconds() / 60:F1} min; " +
                            $"this step {anchors:N0} anchors from {pieces.SelectMany(p => p).Select(e => e.Tokens).Distinct().Count()} sequences");
            }
            if (stream.Tokens >= _nextEval)
            {
                Evaluate(Seconds());
                _nextEval += o.EvalEvery;
            }
            if (o.SaveEvery > 0 && Step % o.SaveEvery == 0)
            {
                Save(finished: false, Seconds());
            }
            // A kept point: scored and written to a folder of its own (a resume passes over the points already behind it).
            foreach (long at in o.KeepAtAnchors.Where(a => a > _keptThrough && stream.Drawn >= a).OrderBy(a => a).ToList())
            {
                _keptThrough = at;
                if (Evals.LastOrDefault() is not { } last || last.Step != Step)
                {
                    Evaluate(Seconds());
                }
                string kept = Path.Combine(folder, $"state-{at}");
                Save(finished: false, Seconds(), kept);
                log?.Invoke($"kept:       step {Step}, {stream.Drawn:N0} anchors trained: state in {kept}");
            }
        }
        Evaluate(Seconds());
        Save(finished: true, Seconds());
        return BlockRunEnd.Finished;
    }
}
