using System.Collections.Concurrent;
using Amql.Inference;

namespace Amql.Server;

// ── Prompts read ahead (docs/server.md, "Reading a prompt ahead") ─────────────────────────────────────────────
//
// A request for no tokens (max_output_tokens: 0) reads its prompt, marks where it stopped and ends. The conversation's
// next request goes on from there. It is work nobody waits for yet, so it gives way to every request for a reply: at
// once while it waits, and at the end of the slice while its prompt is read (what was read is kept, as for a client that
// left). It takes no memory that would cost a kept conversation its place.
internal sealed partial class BatchScheduler
{
    private readonly ConcurrentDictionary<Job, byte> _readAhead = new();

    /// <summary>Prompts read ahead to their end, those that gave way to a request for a reply, and those not begun
    /// because the memory was needed for what is kept.</summary>
    internal long PreparedWhole, PreparedGaveWay, PreparedNoRoom;

    /// <summary>Reads <paramref name="prompt"/> and keeps its state for the next request. With <paramref name="open"/> the
    /// newest message is still being written, so it stops a little inside that message.</summary>
    public PreparedPrompt ReadAhead(TextGenerator g, int[] prompt, GenerationParams p, bool open, CancellationToken cancel)
    {
        // Read as the request that follows will run it: with its virtual-token adapter's ids first (GenerationRun.Virtual.cs).
        var adapter = g.VirtualTokensFor(p);
        int own = adapter?.Tokens ?? 0;
        if (adapter is not null && g.BatchVirtualRefusal(adapter, p) is not null)
        {
            return new PreparedPrompt(false, 0, 0, prompt.Length);   // the request itself will be refused with the reason
        }
        if (adapter is not null)
        {
            (prompt, p) = g.WithVirtualTokens(prompt, p, adapter);
        }
        var (boundary, end) = PromptMark.Ahead(prompt, _turnStart, _userRole, _replyStart, open);
        if (!PrefixReuse || end <= own)
        {
            return new PreparedPrompt(false, 0, 0, prompt.Length - own);
        }
        var run = new GenerationRun(g, prompt[..end], p with { MaxTokens = 1, Contrast = null, Vote = null, Memory = null, Copy = null, NGram = null }, null, cancel, null)
        {
            ReadsAhead = true, NewestFrom = boundary, Virtual = adapter,
        };
        var result = Run(run);
        return new PreparedPrompt(result.FinishReason == ReadAheadDone, result.CachedTokens, Math.Max(0, run.ReadTo - own), prompt.Length - own);
    }

    /// <summary>How a prompt that was read ahead to its end finishes.</summary>
    internal const string ReadAheadDone = "length";

    /// <summary>A request joined the queue: a reply sends the prompts read ahead out of its way, and one of those does
    /// not begin while a reply waits.</summary>
    private void MakeWay(Job arrived)
    {
        if (arrived.Run.ReadsAhead)
        {
            if (_waiting.Any(j => !j.Run.ReadsAhead && !j.Claimed))
            {
                GiveWay(arrived);
            }
            return;
        }
        foreach (var ahead in _readAhead.Keys)
        {
            GiveWay(ahead);
        }
    }

    private void GiveWay(Job ahead)
    {
        if (ahead.Run.GiveWay())
        {
            Interlocked.Increment(ref PreparedGaveWay);
            ClientGone(ahead);   // ends it here if it still waits; else the batch thread sees it at the next slice
        }
    }

    /// <summary>Whether a prompt read ahead may take its memory. A conversation that is kept already, here or on disk, may
    /// take what its next message is about to need, as that message would: kept sequences fill the device down to the
    /// reserve, so asking for spare memory would leave a busy server reading nothing ahead. Anything else must fit beside
    /// everything that is kept.</summary>
    private bool RoomToReadAhead(Job job)
    {
        if (!CudaShim.Enabled || _engine.IsDistributed)
        {
            return true;
        }
        var prompt = job.Run.Prompt;
        var (seq, at) = Reusable(prompt, _engine.Extends((long)prompt.Length + 1), job.Run.Lora, job.Run.Passes, job.Run.ExpertLimit);
        if (GoesOn(Math.Max(at, job.Paged?.Mark ?? 0), prompt.Length))
        {
            return true;
        }
        long need = seq is null ? PromptBytes(prompt, job.Run.Passes) : _engine.GrowthBytes(seq, prompt.Length + 1);
        // Under the floor something kept would leave for it (KvBounds.Leaves).
        return GpuEngine.DeviceMemoryAvailable() - need >= Bounds.Floor;
    }

    /// <summary>Whether so much of the prompt is kept that it is the next step of that conversation, not another one that
    /// begins with the same system block.</summary>
    internal static bool GoesOn(int kept, int prompt) => kept > 0 && kept >= prompt / 2;

    /// <summary>A prompt read ahead that ends before it is begun gives back the state that was taken from disk for it: the
    /// message it was read for has yet to come.</summary>
    private void GiveBackPaged(Job job)
    {
        if (job.Run.ReadsAhead && job.Paged is { } taken && _store is { } store &&
            store.Put(job.Run.Prompt[..taken.Mark], taken.State.View(), DateTime.UtcNow, _engine.PagedBytes(taken.State.View())))
        {
            job.Paged = null;
        }
    }

    /// <summary>The marks of a prompt read ahead: before the newest message, unless what it went on from is there or past it.</summary>
    private static int MarkAhead(GenerationRun run, int reused) => run.NewestFrom > reused ? run.NewestFrom : 0;

    /// <summary>The whole of it is read: it is marked where it ends and kept, and no reply is begun.</summary>
    private void EndAhead(Job job, int[] prompt, int reused)
    {
        var seq = job.Seq!;
        job.Partial = true;   // no sign that the conversation has gone on: the message may never be sent
        job.Run.CachedTokens = reused;
        job.Run.Trace?.Cached(reused);
        ReusedTokens += reused;
        PrefilledTokens += prompt.Length - reused;
        seq.Images = null;
        _readers.Remove(seq);
        if (seq.Position > seq.MarkedAt)
        {
            // Two marks: one stays before the newest message, whatever becomes of it, and the other moves on with it.
            bool replaces = seq.EarlierMarkedAt > 0 && seq.MarkedAt > Math.Max(job.Run.NewestFrom, seq.EarlierMarkedAt);
            Device(() =>
            {
                _engine.Mark(seq, keepEarlier: !replaces);
                return 0;
            });
        }
        _held[seq] = prompt;
        job.Run.ReadTo = seq.Position;
        PreparedWhole++;
        job.Run.Abort(ReadAheadDone);
        Complete(job);
    }
}

/// <summary>What came of reading a prompt ahead: whether it was read to its end, how much of it was kept already, how far
/// the state now goes, and the length of the prompt as it was sent.</summary>
public sealed record PreparedPrompt(bool Whole, int Cached, int ReadTo, int PromptTokens);

internal sealed partial class GenerationRun
{
    /// <summary>Its prompt is read and nothing is said (BatchScheduler.Prepared.cs).</summary>
    public bool ReadsAhead { get; init; }

    /// <summary>Where its newest messages begin (<see cref="PromptMark.Ahead"/>; 0: not known).</summary>
    public int NewestFrom { get; init; }

    /// <summary>How far the prompt was read.</summary>
    public int ReadTo { get; set; }

    private int _gaveWay;

    /// <summary>Ends it for a request that wants a reply; true the first time.</summary>
    public bool GiveWay() => Interlocked.Exchange(ref _gaveWay, 1) == 0;
}
