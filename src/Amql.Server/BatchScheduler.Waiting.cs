using System.Diagnostics;
using System.Globalization;
using Amql.Inference;

namespace Amql.Server;

// ── Requests that wait while a long prompt is read, and requests given up (docs/server.md, "Concurrency") ──────
//
// A long prompt can take minutes. Between two of its slices the requests that have far less to read are read and join
// the running replies, for as long as they leave the long one half of the time. A request whose client has gone ends at
// once while it waits, and at the end of the slice while it is read; what was read of it is kept, since the same
// conversation usually comes back at once.
internal sealed partial class BatchScheduler
{
    private sealed partial class Job
    {
        private int _claimed;

        /// <summary>True for the first to ask: the batch thread, which admits the request, or the client's leaving, which ends it.</summary>
        public bool Claim() => Interlocked.Exchange(ref _claimed, 1) == 0;

        /// <summary>It has been claimed: what is left of it in the queue is passed over.</summary>
        public bool Claimed => Volatile.Read(ref _claimed) != 0;

        /// <summary>Since when its prompt is read (0: not yet), and how much of that time went to requests let in beside it.</summary>
        public long ReadingSince;
        public TimeSpan Lent;

        /// <summary>Its prompt was read in part: what is kept of it is no sign that the conversation has gone on.</summary>
        public bool Partial;

        public readonly long Came = Stopwatch.GetTimestamp();
        public long Queued, AdmittedAt, FirstAt;
        public int Reused, Read;
        public long GoneAt;   // when its client left
        public DateTime GoneUtc;
    }

    /// <summary>What requests let in beside a long prompt may take before it has had as long itself.</summary>
    internal static TimeSpan BesideGrace = TimeSpan.FromSeconds(2);

    /// <summary>A request is let in beside a prompt with at least this many times as much left to read.</summary>
    private const int BesideShare = 2;

    /// <summary>Set false to read every long prompt to its end before the next request is looked at (for tests).</summary>
    internal static bool LetsIn = true;

    /// <summary>Requests let in while a longer prompt was read, those that ended while they waited because their client had
    /// gone, and prompts given up part way whose state was kept.</summary>
    internal long LetInBeside, GoneWaiting, PartKept;

    /// <summary>A pause after each slice of a prompt, for tests of a slow one.</summary>
    internal static TimeSpan ReadDelay;

    /// <summary>Whether the pause after a slice (<see cref="ReadDelay"/>) is on.</summary>
    internal bool Reading { get; private set; }

    /// <summary>For tests: called on the batch thread with the position after each slice read, and once a reply has begun.</summary>
    internal static Action<int>? OnRead;
    internal static Action? OnBegun;

    /// <summary>Requests in the queue.</summary>
    internal int Queue => _waiting.Count;

    // Replies taken from the queue whose prompts are still read: each has a row of the batch coming to it.
    private readonly List<Job> _entering = new();

    /// <summary>The client left. A request that still waits ends here, on the thread that noticed, whatever the batch is at.</summary>
    private void ClientGone(Job job)
    {
        job.GoneUtc = DateTime.UtcNow;
        Volatile.Write(ref job.GoneAt, Stopwatch.GetTimestamp());
        if (!job.Claim())
        {
            return;   // admitted: the batch thread sees it at the next slice or step
        }
        Interlocked.Increment(ref GoneWaiting);
        GiveBackPaged(job);   // BatchScheduler.Prepared.cs
        if (job.Paged is { } paged && _engine.IsDistributed)
        {
            _dropped.Enqueue(paged.State);   // its pages on the nodes, dropped by the batch thread
        }
        (job.Paged, job.Fetched) = (null, null);
        job.Run.Abort("cancelled");
        job.Done.TrySetResult(job.Run.Result!);
    }

    /// <summary>Between two slices of a prompt with <paramref name="left"/> tokens still to read: requests with far less to
    /// read come in, one after another, while the long prompt has had its share of the time.</summary>
    private void LetOthersIn(Job reading, int left, List<Job> active)
    {
        if (!LetsIn || reading.Run.Residual is not null || (_waiting.Count == 0 && _deferred is null))
        {
            return;
        }
        EndCancelled(active);
        // One let in may let in shorter ones in turn; each has at most half as much to read as the one around it.
        while (_awaitingRoom.Count == 0 && !reading.Run.Cancelled && Beside(reading, left, active) is { } job)
        {
            long start = Stopwatch.GetTimestamp();
            LetInBeside++;
            _entering.Add(job);
            try
            {
                Admit(job, active);
            }
            finally
            {
                _entering.Remove(job);
                reading.Lent += Stopwatch.GetElapsedTime(start);
            }
        }
    }

    // The first request in the queue that may come in beside the one being read, claimed.
    private Job? Beside(Job reading, int left, List<Job> active)
    {
        // One that waits for rows has the next ones; one that waits for memory lets those pass that fit.
        if (_deferred is { Claimed: false } && !_forMemory)
        {
            return null;
        }
        int free = GpuEngine.MaxBatch - active.Sum(RowsFor) - _entering.Sum(j => active.Contains(j) || j.Done.Task.IsCompleted ? 0 : RowsFor(j));
        var own = Stopwatch.GetElapsedTime(reading.ReadingSince) - reading.Lent;
        foreach (var job in _waiting.ToArray().Prepend(_deferred))
        {
            if (job is null || job.Claimed || job.Run.Cancelled || job.Run.Residual is not null || RowsFor(job) > free)
            {
                continue;
            }
            int read = LeftToRead(job);
            var takes = _readRowsPerSecond > 0 ? TimeSpan.FromSeconds(read / _readRowsPerSecond) : TimeSpan.Zero;
            if ((long)read * BesideShare > left || reading.Lent + takes > own + BesideGrace || !MemoryFor(job, []) || !job.Claim())
            {
                continue;
            }
            if (ReferenceEquals(job, _deferred))
            {
                (_deferred, _forMemory) = (null, false);
            }
            return job;
        }
        return null;
    }

    /// <summary>How much of a waiting request's prompts would be read, given what is kept for them.</summary>
    private int LeftToRead(Job job)
    {
        var run = job.Run;
        int have = 0;
        if (PrefixReuse)
        {
            have = Reusable(run.Prompt, _engine.Extends((long)run.Prompt.Length + Math.Min(run.Budget, 16384)), run.Lora, run.Passes, run.ExpertLimit).At;
            if (run.PlainState)
            {
                have = Math.Max(have, Math.Max(job.Paged?.Mark ?? 0, Math.Max(job.Fetched?.Mark ?? 0, job.Prefix is { State: not null } p ? p.Boundary : 0)));
            }
        }
        return run.Prompt.Length - have + (run.Contrast?.Without.Length ?? 0);
    }

    /// <summary>A reply whose client left while its prompt was read, between two slices: it ends, and what was read stays
    /// for the conversation's next request, marked where the reading stopped (beside the mark it went on from).</summary>
    private void GiveUp(Job job, int[] prompt)
    {
        job.Partial = true;
        if (job.Seq is { } seq)
        {
            try
            {
                KeepPart(job, seq, prompt);
            }
            catch (Exception e)
            {
                _held.Remove(seq);   // released with the reply
                _log?.Invoke($"kv: what was read of a cancelled request is not kept: {e.Message}");
            }
        }
        job.Run.Abort("cancelled");
        Complete(job);
    }

    /// <summary>Ends the running replies whose clients left, before others are let in: the next request of the same
    /// conversation, often already waiting, takes up the sequence they held, and their rows.</summary>
    private void EndCancelled(List<Job> active)
    {
        var joining = new List<Job>();
        for (int i = active.Count - 1; i >= 0; i--)
        {
            var job = active[i];
            if (job.Run.Cancelled && job.Run.Next() is null)
            {
                job.Pending = null;
                active.RemoveAt(i);
                Finished(job, joining, active.Count);
            }
        }
        active.AddRange(joining);
    }

    private void GiveUpCancelled(List<Admission> group)
    {
        foreach (var a in group.Where(a => a.Job.Run.Cancelled).ToList())
        {
            group.Remove(a);
            GiveUp(a.Job, a.Prompt);
        }
    }

    private void KeepPart(Job job, GpuSequence seq, int[] prompt)
    {
        bool media = seq.Images is not null;
        seq.Images = null;
        if (!PrefixReuse || job.Run.Residual is not null || seq.Position <= 0)
        {
            return;
        }
        int before = Math.Max(0, seq.MarkedAt);
        if (!media && seq.Position - before >= MarkSpan && !(CudaShim.Enabled && Bounds.Short(GpuEngine.DeviceMemoryAvailable())))
        {
            Device(() =>
            {
                _engine.Mark(seq, keepEarlier: before > 0);
                return 0;
            });
        }
        if (seq.MarkedAt <= 0)
        {
            return;
        }
        var held = prompt[..Math.Min(prompt.Length, seq.Position)];
        _held[seq] = held;
        // The adapters' readers at the marks it still has go on with it.
        var readers = (job.Readers ?? []).Where(r => r.At == seq.MarkedAt || r.At == seq.EarlierMarkedAt).Select(r => r with { Prompt = held }).ToArray();
        if (readers.Length > 0)
        {
            _readers.AddOrUpdate(seq, readers);
        }
        else
        {
            _readers.Remove(seq);
        }
        PartKept++;
        _log?.Invoke($"kv: a cancelled request's prompt was read to {seq.Position} of {prompt.Length} tokens; kept, marked at {seq.MarkedAt}");
    }

    /// <summary>One line for each request the batch served: its conversation (part of the header's hash), its wait, what
    /// was read and reused, when its first token was ready and, for one that was given up, when and how soon it ended.</summary>
    private void LogRequest(Job job)
    {
        if (_log is not { } log)
        {
            return;
        }
        long now = Stopwatch.GetTimestamp();
        static string Ms(long from, long to) => Stopwatch.GetElapsedTime(from, to).TotalMilliseconds.ToString("F0", CultureInfo.InvariantCulture);
        string text = $"request{(job.Run.Trace is { } trace ? $" {trace.Id}" : "")}: session {(job.Run.Session is { Length: >= 12 } s ? s[..12] : "none")}, " +
            (job.AdmittedAt == 0 ? $"never admitted in {Ms(job.Came, now)} ms" : $"waited {Ms(job.Came, job.AdmittedAt)} ms ({Ms(job.Queued, job.AdmittedAt)} ms queued)") +
            $", prompt {job.Run.Prompt.Length} tokens, {job.Read} read, {job.Reused} reused, " +
            (job.FirstAt == 0 ? "no first token" : $"first token after {Ms(job.Came, job.FirstAt)} ms") + $", {Ms(job.Came, now)} ms in all";
        // A call that ends its turn cancels the reply's token too: only a client that left counts here.
        if (Volatile.Read(ref job.GoneAt) is not 0 and var gone && job.Run.Trace?.Aborted.IsCancellationRequested != false)
        {
            text += string.Create(CultureInfo.InvariantCulture, $"; cancelled at {job.GoneUtc:HH:mm:ss.fff}, stopped {Ms(gone, now)} ms later ") +
                (job.AdmittedAt == 0 ? "while it waited" : job.FirstAt == 0 ? "while its prompt was read" : "while it replied");
        }
        log(text);
    }
}
