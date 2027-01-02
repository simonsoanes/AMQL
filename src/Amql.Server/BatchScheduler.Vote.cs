using Amql.Entail;
using Amql.Inference;

namespace Amql.Server;

// Fork and vote, the scheduler's side. A reply with a vote reasons as any other; where its reasoning
// closes it pauses (GenerationRun.AtFork), its sequence is forked (GpuEngine.Fork: a device copy of the
// KV rows and recurrent state), and the forks join the batch as answers of their own beside it. They
// step together, one weight read for all of them, so K answers cost about one answer's steps. When
// the last of them ends, AnswerVote chooses, and the reply ends with the chosen answer.
internal sealed partial class BatchScheduler
{
    /// <summary>The answers of one reply's vote: the reply itself (answer 0) and its forks.</summary>
    private sealed class VoteGroup(Job parent)
    {
        public readonly Job Parent = parent;
        public readonly List<Job> Forks = new();
        public readonly List<Job> Finished = new();
        public string? Note;
    }

    // Replies paused at their fork until the batch has rows for all their answers. While one waits,
    // no new request is admitted, so the rows free up as running replies end.
    private readonly List<Job> _awaitingRoom = new();

    /// <summary>A reply's steps are over for now: it has finished, or it waits to be forked.
    /// Answers of a vote wait for each other; the reply's result is set once all have ended.</summary>
    private void Finished(Job job, List<Job> joining, int occupied)
    {
        if (job.Run.AtFork)
        {
            int room = GpuEngine.MaxBatch - occupied - joining.Count;
            if (room >= job.Run.Vote!.Answers || occupied + joining.Count == 0)
            {
                Fork(job, joining);
            }
            else
            {
                _awaitingRoom.Add(job);
            }
            return;
        }
        if (job.Group is not { } group)
        {
            Complete(job);
            return;
        }
        Release(job);   // its sequence and adapters go now; the reply waits for the other answers
        group.Finished.Add(job);
        if (group.Finished.Count == group.Forks.Count + 1)
        {
            Conclude(group);
        }
    }

    /// <summary>Forks the replies waiting for rows, as far as the batch has room for all their answers.</summary>
    private void ForkWaiting(List<Job> active)
    {
        for (int i = 0; i < _awaitingRoom.Count; i++)
        {
            var job = _awaitingRoom[i];
            if (job.Run.Cancelled)
            {
                // Its client went while it waited for rows: it ends here, unforked.
                _awaitingRoom.RemoveAt(i--);
                job.Run.Abort("cancelled");
                Finished(job, active, 0);
                continue;
            }
            if (GpuEngine.MaxBatch - active.Sum(RowsFor) >= job.Run.Vote!.Answers || active.Count == 0)
            {
                _awaitingRoom.RemoveAt(i--);
                Fork(job, active);
            }
        }
    }

    /// <summary>
    /// Forks a paused reply's answers: each a copy of its sequence, a run of its own that does not
    /// think, and its own copy of the adapters brought to where the reply's stand. The reply goes on
    /// as answer 0 with its answer held back. When the device cannot hold the copies (after kept
    /// sequences have been let go), the vote runs with fewer, or not at all, and the reply answers once.
    /// </summary>
    private void Fork(Job job, List<Job> joining)
    {
        var run = job.Run;
        var vote = run.Vote!;
        var group = new VoteGroup(job);
        try
        {
            for (int i = 1; i < vote.Answers; i++)
            {
                var seq = ForkSequence(job.Seq!, out string? why);
                if (seq is null)
                {
                    group.Note = $"{i - 1} of {vote.Answers - 1} answers forked: {why}";
                    break;
                }
                var fork = new Job(run.Branch(i)) { Seq = seq, Group = group, Prior = job.Prior };
                group.Forks.Add(fork);
            }
            if (group.Forks.Count >= 2)
            {
                // Each fork's adapters read the prompt and the reasoning as the reply's own did, token
                // for token, and rule on the first answer token from there.
                var logits = run.ForkLogits;
                var reasoning = run.Generated.Take(run.ForkAt).ToArray();
                Parallel.ForEach(group.Forks, fork =>
                {
                    // The reply's own adapters, even when the live set has changed since it began.
                    fork.Held = LiveAdapters.Again(job.Held);
                    fork.Adapters = fork.Held.Select(a => a.Root.Sibling()).ToArray();
                    var verdict = EntailVerdict.Merge(fork.Adapters.Select(a =>
                    {
                        a.Reset();
                        var v = a.Prefill(run.Prompt[run.VirtualCount..]);   // a virtual-token adapter's ids stand for no token
                        foreach (int token in reasoning)
                        {
                            v = a.Step(token);
                        }
                        return v;
                    }).ToList());
                    fork.Run.Begin(() => logits, verdict, fork.Prior);
                });
            }
        }
        catch (Exception e)
        {
            group.Note = $"the answers could not be forked: {(e is AggregateException a ? a.InnerExceptions[0].Message : e.Message)}";
            DropForks(group);
        }
        if (group.Forks.Count < 2)
        {
            DropForks(group);
            run.Resume(voting: false, group.Note ?? "the answers could not be forked");
            Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} vote: not run ({group.Note}); one answer");
            joining.Add(job);
            return;
        }
        job.Group = group;
        run.Resume(voting: true);
        Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} vote: reasoning closed after {run.ForkAt} tokens; " +
                                $"{group.Forks.Count + 1} answers from it{(group.Note is null ? "" : $" ({group.Note})")}");
        joining.Add(job);
        joining.AddRange(group.Forks);
    }

    /// <summary>Lets go of forks that will not run (as far as the device lets it).</summary>
    private void DropForks(VoteGroup group)
    {
        foreach (var fork in group.Forks)
        {
            try
            {
                Release(fork);
            }
            catch (InvalidOperationException)
            {
                // The device failed; the reply's next step reports it.
            }
        }
        group.Forks.Clear();
    }

    /// <summary>A copy of the sequence, letting kept sequences go (least recently used first) when
    /// the device has no room for it; null, and why, when it still has none.</summary>
    private GpuSequence? ForkSequence(GpuSequence source, out string? why)
    {
        while (true)
        {
            try
            {
                why = null;
                return Device(() => _engine.Fork(source));
            }
            catch (InvalidOperationException) when (_free.Count > 0)
            {
                Evict(_free[0], "making room for a vote's answers");
            }
            catch (InvalidOperationException e)
            {
                why = e.Message;
                return null;
            }
        }
    }

    /// <summary>Every answer has ended: the vote chooses, and the reply ends with that answer.</summary>
    private void Conclude(VoteGroup group)
    {
        var parent = group.Parent;
        var own = parent.Run.Result!;
        string forkText = parent.Run.ForkText;
        var forks = group.Forks.Select(f => f.Run.Result!).ToList();
        string OwnAnswer() => own.Text.Length >= forkText.Length && own.Text.StartsWith(forkText, StringComparison.Ordinal)
            ? own.Text[forkText.Length..] : "";
        var answers = new List<(string Text, bool Complete)> { (OwnAnswer(), own.FinishReason == "stop") };
        answers.AddRange(forks.Select(f => (f.Text, f.FinishReason == "stop")));
        var (chosen, agreed, abstained, key) = AnswerVote.Choose(answers);
        int forkTokens = forks.Sum(f => f.CompletionTokens);
        string? note = group.Note ?? (agreed < 2 ? "no two answers agreed: the reply's own answer" : null);
        var report = new VoteReport(answers.Count, agreed, abstained, chosen, key, forkTokens, note);
        GenerationResult result;
        if (chosen == 0)
        {
            result = own with { CompletionTokens = own.CompletionTokens + forkTokens, Vote = report };
        }
        else
        {
            var winner = forks[chosen - 1];
            result = new GenerationResult(forkText + winner.Text, winner.FinishReason, own.PromptTokens, own.CompletionTokens + forkTokens)
            {
                Tokens = parent.Run.Generated.Take(parent.Run.ForkAt).Concat(winner.Tokens).ToList(),
                Looped = winner.Looped is { } once ? forkText + once : null,
                Vote = report,
            };
        }
        Console.Error.WriteLine($"{DateTime.Now:HH:mm:ss.fff} {report.Summary()}");
        try
        {
            parent.Run.Conclude(result);   // sends the chosen answer to a streaming client
            parent.Done.TrySetResult(result);
        }
        catch (Exception e)
        {
            parent.Done.TrySetException(e);
        }
    }
}
