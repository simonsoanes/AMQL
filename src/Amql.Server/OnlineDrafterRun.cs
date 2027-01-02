using System.Diagnostics;
using System.Text.Json.Nodes;
using Amql.Cli;
using Amql.Inference;
using Amql.Train;
using Amql.Train.Block;

namespace Amql.Server;

/// <summary>One synthetic question, one speculative answer, one update. No replay or reply store.</summary>
internal static class OnlineDrafterRun
{
    private static readonly string[] Topics =
    [
        "a small programming task", "science", "a practical calculation", "history", "travel",
        "debugging", "explaining a concept to a beginner", "editing a paragraph", "logic", "everyday planning"
    ];

    /// <summary>The progress a resume goes on from. A save writes the new progress as <see cref="BlockRunProgress.Pending"/>,
    /// then the state, then renames the pending progress over <see cref="BlockRunProgress.File"/>; each write is flushed and
    /// renamed into place. So a stop anywhere in a save leaves either the old state with the old progress (a pending one
    /// ahead of the state, not yet meant, is dropped), or the new state with a pending progress of its own step, which is
    /// the progress (the save is finished on resume, a finished run's last save included). A state ahead of both is a save
    /// from before the pending file: its weights go on with the older counts. Progress ahead of the state means the state
    /// was lost or replaced, and is refused.</summary>
    internal static (BlockRunProgress? Progress, bool FromPending) Reconcile(BlockRunProgress? saved, BlockRunProgress? pending,
        int stateSteps, Action<string> log)
    {
        if (pending is not null && pending.Step == stateSteps)
        {
            log($"resume:     finishing the save of step {stateSteps} that stopped after its state was written");
            return (pending, true);
        }
        int step = saved?.Step ?? 0;
        if (step == stateSteps) return (saved, false);
        if (step > stateSteps)
            throw new InvalidDataException($"The online progress is at step {step}, but the saved state only at {stateSteps}: the state was lost or replaced.");
        log($"resume:     the state is at step {stateSteps}, its progress at {step} (a save from before the pending progress, stopped " +
            "between its two writes): the weights go on with the older counts");
        return (saved, false);
    }

    public static BlockRunEnd Run(DrafterRunContext c, GpuEngine engine, CudaBackend gpu, DrafterTrainerParts parts,
        Action<Action> turn, int anchors, JsonObject memory, CancellationToken pause)
    {
        var o = c.Request.Options;
        var trainer = parts.Trainer;
        var schedule = DrafterJob.RunOptions(o, anchors);
        var (prompt, stop, decode) = DrafterJob.OnlineTokenizer(c.Container);
        string progressPath = Path.Combine(c.State, BlockRunProgress.File), pendingPath = Path.Combine(c.State, BlockRunProgress.Pending);
        var (saved, fromPending) = Reconcile(BlockRunProgress.Read(c.State), BlockRunProgress.Read(c.State, BlockRunProgress.Pending),
            trainer.Steps, c.Log);
        if (fromPending) File.Move(pendingPath, progressPath, overwrite: true);
        else File.Delete(pendingPath);   // none, or one ahead of the state that its save never reached
        long answers = saved?.Sequences ?? 0, tokens = saved?.Tokens ?? 0, seen = saved?.Anchors ?? 0;
        long attempt = saved?.Records ?? 0;
        var clock = Stopwatch.StartNew();
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(pause, c.Live.Stop.Token);
        var cancel = linked.Token;
        void Save(bool finished)
        {
            // The progress first, as pending; then the state; then the progress into place (Reconcile says why).
            new BlockRunProgress(trainer.Steps, answers, tokens, seen, 0, 0, new() { ["online"] = tokens },
                clock.Elapsed.TotalSeconds + (saved?.Seconds ?? 0), finished) { Records = attempt }.Write(c.State, BlockRunProgress.Pending);
            trainer.SaveState(c.State);
            File.Move(pendingPath, progressPath, overwrite: true);
            var snapshot = (JsonObject)memory.DeepClone();
            snapshot["trainer_peak_bytes"] = gpu.PeakBytes;
            c.Live.Memory = snapshot;
            File.WriteAllText(Path.Combine(c.Dir, DrafterRunRoutes.StatusFile),
                new JsonObject { ["memory"] = snapshot.DeepClone() }.ToJsonString());
        }

        c.Live.Phase = "running";
        int misses = 0;
        try
        {
            while (tokens < o.Tokens)
            {
                cancel.ThrowIfCancellationRequested();
                long serial = attempt + o.Seed;
                string topic = Topics[(int)(serial % Topics.Length)];
                int[] seed = prompt($"Write just one short user question about {topic}. Example number {serial}. Do not answer it.");
                if (seed.Length >= o.MaxPositions)
                    throw new ArgumentException("Increase max_positions to fit the question template.");
                double progress = (double)tokens / (o.ScheduleTokens > 0 ? o.ScheduleTokens : o.Tokens);
                trainer.SelectorWeight = schedule.SelectorWeightAt(progress);
                double rate = schedule.RateAt(trainer.Steps + 1, progress);
                (double Loss, int Tokens, int Anchors) step = default;
                turn(() =>
                {
                    step = trainer.RunOnline(ptr =>
                    {
                        int[] question = engine.OnlineDraftReply(seed, stop, Math.Min(64, o.MaxTokens), ptr, parts.Policy.TapLayers, trainer.TapWidth, o.MaxPositions, cancel);
                        string text = decode(question[seed.Length..]).Trim();
                        int[] request = prompt(text.Length == 0 ? $"Explain {topic}." : text);
                        if (request.Length + parts.Policy.Block > o.MaxPositions)
                            throw new ArgumentException("Increase max_positions to fit the generated request and one draft block.");
                        trainer.OnlinePromptLength = request.Length;
                        return engine.OnlineDraftReply(request, stop, o.MaxTokens, ptr, parts.Policy.TapLayers, trainer.TapWidth, o.MaxPositions, cancel);
                    }, o.MaxPositions, anchors);
                    if (step.Anchors == 0) return;
                    if (!double.IsFinite(step.Loss)) throw new ArithmeticException("Non-finite online drafter loss.");
                    trainer.Update((float)rate, schedule.Clip, schedule.Beta1, schedule.Beta2);
                    gpu.Synchronize();
                });
                attempt++;
                if (step.Anchors == 0)
                {
                    if (++misses >= 8) throw new InvalidOperationException("Eight replies were too short for a complete draft block.");
                    continue;
                }
                misses = 0;
                answers++;
                tokens += step.Tokens;
                seen += step.Anchors;
                c.Live.Online = new(trainer.Steps, tokens, seen);
                c.Log($"online: step {trainer.Steps}, {tokens} tokens, {step.Anchors} anchors, loss {step.Loss:F5}, peak {gpu.PeakBytes} bytes");
                if (trainer.Steps % o.SaveEvery == 0 && tokens < o.Tokens) Save(false);
            }
            Save(true);
            return BlockRunEnd.Finished;
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested)
        {
            if (c.Live.Stop.IsCancellationRequested) return BlockRunEnd.Stopped;
            Save(false);
            return BlockRunEnd.Paused;
        }
    }
}
