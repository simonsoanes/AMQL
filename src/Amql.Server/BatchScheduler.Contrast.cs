using Amql.Inference;

namespace Amql.Server;

// Contrastive context decoding on the batch: a reply with a contrast gets a second sequence, the
// prompt without its context, which steps beside it as another row of the same pass and is fed every
// token the reply takes. It takes a row of the batch (a contrasted reply counts as two), is prefilled
// with prefix reuse as any prompt is (an agent's next turn finds the last turn's state without its
// context, kept as any finished sequence is), and in the reply's thinking, when the contrast covers
// only the answer, it does not step: the thinking is read into it in one prefill when the answer
// begins. Speculation verifies one sequence's drafts, so a contrasted reply speculates only while it
// is not contrasted (its thinking, alone on the batch) and steps as two rows from its answer on.
internal sealed partial class BatchScheduler
{
    private sealed partial class Job
    {
        public GpuSequence? Without;     // the prompt without its context
        public float[]? WithoutLogits;   // its logits after the prompt, until it first steps
        public int WithoutFed;           // the reply's tokens it has run
        public int WithoutRow = -1;      // its row in this step, or -1 when it did not step
    }

    /// <summary>A reply taken from the queue that needs more rows than the batch had free: the next to join.</summary>
    private Job? _deferred;

    /// <summary>Reply tokens read into contrast sequences by a catch-up prefill (thinking skipped), for the log.</summary>
    public long ContrastCaughtUp;

    /// <summary>Rows of a step a reply takes: two with a contrast.</summary>
    private static int RowsFor(Job job) => job.Seq is null
        ? (job.Run.Contrast is null ? 1 : 2)
        : (job.Without is null ? 1 : 2);

    // A reply that waits for memory does not wait for the next step: the running one goes on speculating.
    private bool Waiting => _deferred is not null ? !_forMemory : _waiting.Count > 0;

    /// <summary>Whether <see cref="_deferred"/> waits for memory rather than rows, and when that is looked at next.</summary>
    private bool _forMemory;
    private long _memoryLookAt;

    /// <summary>Whether the reply's prompt fits under the memory limit beside the running ones and those joining with
    /// it. What it would go on from is counted twice over, as kept and as needed, so a long conversation that is
    /// here already is not held back for its length. Alone, a reply never waits: nothing would end to let it in.</summary>
    private bool MemoryFor(Job job, List<Job> active)
    {
        if (!CudaShim.Enabled || _engine.IsDistributed || Bounds is not { Limited: true } bounds)
        {
            return true;
        }
        long need = active.Where(j => j.Seq is null).Append(job).Sum(j =>
            PromptBytes(j.Run.Prompt, j.Run.Passes) + (j.Run.Contrast is { } c ? PromptBytes(c.Without, j.Run.Passes) : 0));
        return bounds.Fits(need, GpuEngine.DeviceMemoryAvailable(), _free.Sum(_engine.DeviceBytes));
    }

    private long PromptBytes(int[] prompt, int passes) => _engine.CacheBytes(prompt.Length + 1, ExactFor(prompt), _paging.ExactF16, passes);

    /// <summary>The next reply that fits the rows the batch has free, in the order they came.</summary>
    private bool TakeWaiting(List<Job> active, out Job job)
    {
        job = null!;
        int free = GpuEngine.MaxBatch - active.Sum(RowsFor);
        if (_deferred is { Claimed: true })
        {
            (_deferred, _forMemory) = (null, false);   // its client went while it waited
        }
        if (_deferred is { } deferred)
        {
            if (RowsFor(deferred) > free)
            {
                return false;
            }
            if (_forMemory && !deferred.Run.Cancelled)
            {
                long now = Environment.TickCount64;
                if (now < _memoryLookAt)
                {
                    return false;
                }
                _memoryLookAt = now + 100;
                if (!MemoryFor(deferred, active))
                {
                    return false;
                }
            }
            _forMemory = false;
            _deferred = null;
            job = deferred;
            return deferred.Claim() || TakeWaiting(active, out job);
        }
        Job? next;
        do
        {
            if (free <= 0 || !_waiting.TryTake(out next))
            {
                return false;
            }
        }
        while (next.Claimed);   // given up, or let in beside a long prompt (BatchScheduler.Waiting.cs)
        bool rows = RowsFor(next) <= free;
        if (!rows || !MemoryFor(next, active))
        {
            _deferred = next;
            _forMemory = rows;
            if (rows)
            {
                _log?.Invoke($"a request of {next.Run.Prompt.Length} prompt tokens waits for the running ones: with it the memory in use would pass the limit");
            }
            return false;
        }
        job = next;
        return next.Claim() || TakeWaiting(active, out job);
    }

    /// <summary>Gives a reply with a contrast its second sequence, prefilled with the prompt without
    /// its context. On a failure (no memory for it, say) the reply runs plain, and the log says why.</summary>
    private void AdmitWithout(Job job, List<Job> active, long planned)
    {
        if (job.Run.Contrast is not { } plan)
        {
            return;
        }
        if (job.Run.Lora is not null)
        {
            // The second sequence would have to run the reply's LoRA, and a kept base state must never serve it:
            // a reply with a LoRA beside the weights runs plain.
            ContrastPrompt.Log("runs plain: the reply runs a LoRA beside the weights");
            job.Run.DropContrast();
            return;
        }
        int[] w = plan.Without;
        try
        {
            var seq = Device(() =>
            {
                var (s, at) = PrefixReuse ? Reusable(w, _engine.Extends(planned), null, job.Run.Passes, job.Run.ExpertLimit) : (null, 0);
                if (s is not null && Beside(s, at, w) is { } own)
                {
                    s = own;
                }
                else if (s is not null)
                {
                    Wake(s, 0);
                    _free.Remove(s);
                    _copyIndexes.Remove(s);   // the contrast sequence does not use copy drafts
                    _usedAt.Remove(s);
                    _engine.Rewind(s, earlier: at != s.MarkedAt);
                }
                else
                {
                    s = _engine.NewSequence(job.Run.Passes);
                    _engine.SetExactRows(s, ExactFor(w), _paging.ExactF16);
                }
                _engine.SetExpertLimit(s, job.Run.ExpertLimit);
                _held.Remove(s);
                return s;
            });
            job.Without = seq;
            int reused = seq.Position;
            Reserve(seq, w.Length + 1, planned);
            int mark = MarkFor(w);
            if (PrefixReuse && mark > seq.Position)
            {
                Read(job, seq, w, mark, active);
                Device(() =>
                {
                    _engine.Mark(seq);
                    return 0;
                });
            }
            job.WithoutLogits = Read(job, seq, w, w.Length, active);
            _held[seq] = w;
            ReusedTokens += reused;
            PrefilledTokens += w.Length - reused;
            ContrastPrompt.Log($"a={plan.Alpha:0.##} against the prompt with {plan.What} ({reused} reused); " +
                $"{(plan.InThinking ? "thinking and answer" : "the answer only")}" +
                (Drafts > 0 && _engine.HasDrafter
                    ? plan.InThinking ? "; no speculation for this reply (it runs two sequences)" : "; speculation while it thinks, none in the answer (two sequences)"
                    : ""));
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            ContrastPrompt.Log($"runs plain: the second sequence could not be set up ({e.Message})");
            if (job.Without is { } failed)
            {
                job.Without = null;
                _held.Remove(failed);
                Device(() =>
                {
                    _engine.Release(failed);
                    return 0;
                });
            }
            job.WithoutLogits = null;
            job.Run.DropContrast();
        }
    }

    /// <summary>The reply's first step reads the second sequence's logits after its prompt.</summary>
    private static void BeginWithout(Job job)
    {
        if (job.WithoutLogits is { } logits && job.Run.WantsContrast)
        {
            job.Run.FedWithout(() => logits);
        }
    }

    /// <summary>Adds this step's contrast rows to the batch: each reply whose next step is
    /// contrasted steps its second sequence with the same token, once that has read every token
    /// before it (the thinking it skipped, in one prefill).</summary>
    private void AddWithout(List<Job> active, List<GpuSequence> seqs, List<int> tokens)
    {
        foreach (var job in active)
        {
            job.WithoutRow = -1;
            if (job.Without is not { } seq || !job.Run.WantsContrast)
            {
                continue;
            }
            var generated = job.Run.Generated;
            int behind = generated.Count - 1 - job.WithoutFed;
            if (behind > 0)
            {
                var lag = new int[behind];
                for (int k = 0; k < behind; k++)
                {
                    lag[k] = generated[job.WithoutFed + k];
                }
                Device(() => _engine.Prefill(seq, lag));
                job.WithoutFed += behind;
                ContrastCaughtUp += behind;
            }
            job.WithoutRow = seqs.Count;
            seqs.Add(seq);
            tokens.Add(job.Token);
        }
    }

    /// <summary>In a speculative step, where the reply's next token is the first to be contrasted (its
    /// answer begins): the second sequence reads every token it has not, and the reply chooses that
    /// token with its logits. True then; the speculative step ends there, and the reply goes on in
    /// the batch's steps with both rows.</summary>
    private bool ContrastBegins(Job job)
    {
        if (job.Without is not { } seq || !job.Run.WantsContrast)
        {
            return false;
        }
        var generated = job.Run.Generated;
        int behind = generated.Count - job.WithoutFed;
        if (behind <= 0)
        {
            return false;
        }
        var lag = new int[behind];
        for (int k = 0; k < behind; k++)
        {
            lag[k] = generated[job.WithoutFed + k];
        }
        var logits = Device(() => _engine.Prefill(seq, lag));
        job.WithoutFed += behind;
        ContrastCaughtUp += behind;
        job.WithoutLogits = null;
        job.Run.FedWithout(() => logits);
        return true;
    }

    /// <summary>After the step: the reply reads its second sequence's row (after <see cref="GenerationRun.Fed"/>).</summary>
    private void FeedWithout(Job job)
    {
        if (job.WithoutRow < 0)
        {
            return;
        }
        job.WithoutFed++;
        job.WithoutLogits = null;
        int row = job.WithoutRow;
        job.Run.FedWithout(() => _engine.HostLogits(row));
    }

    /// <summary>The reply is over: its second sequence is kept for the next request, as any
    /// finished sequence is, and the log says what the contrast did.</summary>
    private void ReturnWithout(Job job)
    {
        if (job.Without is not { } seq)
        {
            return;
        }
        job.Without = null;
        job.WithoutLogits = null;
        var run = job.Run;
        if (run.Result is { } result)
        {
            ContrastPrompt.Log($"{run.ContrastSteps} of {result.CompletionTokens} tokens contrasted, the top token changed at {run.ContrastChanged}" +
                (run.ContrastFallbacks > 0 ? $", {run.ContrastFallbacks} in a call's grammar chose plain" : "") +
                (run.ContrastHeld > 0 ? $", {run.ContrastHeld} steps left to the model's own logits (a call's opening or structure)" : ""));
        }
        Return(seq);
    }
}
