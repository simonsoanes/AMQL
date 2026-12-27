using System.Runtime.InteropServices;

namespace Amql.Inference;

/// <summary>
/// Several sequences stepped together on the visit path (GpuEngine.Visits.cs), and
/// a sequence's marks there.
/// <para>
/// A batch step takes one of three forms, each row the lone step's to the bit
/// whatever the other rows are (for sequences that hold the same rows: an
/// attention's split count follows a slot's capacity); a lone sequence takes the
/// lone step's code unchanged.
/// Shared (GpuEngine.VisitRows.cs): the sequences' tokens walk the schedule
/// together as rows of the scratch; the launches that read only weights run once
/// for the rows on the B-row form of the step's GEMV, each weight read once, and
/// those on a sequence's own slot once a sequence.
/// Queued, for a plan with an op the shared walk does not take
/// (<see cref="SharedBatchRefusal"/>), under residual steering, or with
/// <see cref="ShareBatchRows"/> off: each sequence's own step, queued on the
/// engine's stream one after another, with one wait for all of them: sequence
/// i's token and position go to the device, its captured graph is replayed (the
/// graph a lone step replays), and its logits are copied to host row i. That
/// saves the host's wait per sequence only: each weight is read once a sequence.
/// In turn (below): each sequence's step waited for.
/// </para>
/// <para>
/// What makes that sound, and what an op added to the visit path must keep to
/// (docs/depth-ops.md, "Batches"): everything a sequence carries from one token to
/// the next is in its <see cref="DepthSequence"/> (its slots' rows by position,
/// and fixed-size state registered with <see cref="SeqCarried"/>); the engine's
/// scratch is written before it is read within a step; positions are read from
/// device memory. A plan with an op that cannot keep to it says so in
/// <see cref="VisitBatchRefusal"/>, and the engine then steps one sequence at a time.
/// </para>
/// <para>
/// A step that leaves the loop by its own test (<see cref="LoopExit"/>), a tapped
/// or calibrating step and one under a response-only steering table wait for the
/// device inside the step, so a batch of those runs its sequences in turn: the
/// same rows, without the shared wait. Each sequence then takes its own number
/// of loop passes (<see cref="LastBatchLoopPasses"/>). So a per-token loop exit
/// is not shared between rows yet: rows that leave after different passes would
/// have to drop out of the later passes' launches. Without graphs a batch shares
/// its launches run directly, or runs in turn where it cannot share.
/// </para>
/// <para>
/// A mark saves the carried state and, for a windowed slot, the window's rows
/// before the position (a ring overwrites them once the sequence has read a
/// chunk past the mark); a full slot's rows before the mark stay where they are.
/// Two marks a sequence, as on the layer path. Not here: forks, saved and
/// restored marks, restart points, drafts and verifies.
/// </para>
/// </summary>
public sealed partial class GpuEngine
{
    private string? _visitBatchRefusal;

    /// <summary>Why a plan run by visits cannot step several sequences together, or null: an op whose
    /// state is not the sequence's. Every op of the visit path today keeps its state in the sequence's
    /// slots; an op that cannot names itself here (what it computes, not a model).</summary>
    internal static string? VisitBatchRefusal(ComponentOpPlan plan) => null;

    /// <summary>Whether a mark can be saved outside the device and restored: not on a plan run by
    /// visits, whose marks stay on their sequence.</summary>
    public bool SavesMarks => _visits is null;

    /// <summary>The loop passes each sequence of the last batch step ran, in order; null when the
    /// batch ran every pass (no <see cref="LoopExit"/>).</summary>
    public IReadOnlyList<int>? LastBatchLoopPasses { get; private set; }

    /// <summary>Batch steps the visit path ran with one wait (shared or queued), and those it ran sequence by sequence.</summary>
    public long VisitBatchesTogether { get; private set; }
    public long VisitBatchesInTurn { get; private set; }

    /// <summary>What a mark saves on the visit path: a copy of each carried buffer, and of each
    /// windowed slot's rows before the mark (in position order).</summary>
    internal sealed class DepthMark
    {
        public (IntPtr Ptr, long Bytes)[] Carried = [];
        public (IntPtr K, IntPtr V, int Room, int Rows)[] Rings = [];
        public WindowMemorySequence.Mark? Walk;   // a stream-mixed stack's (GpuEngine.WindowMemory.cs), in place of both
    }

    /// <summary>Fixed-size state a sequence carries from token to token (a convolution's history,
    /// a recurrence's state): zeroed, owned by the sequence, and copied whole by its marks.</summary>
    private IntPtr SeqCarried(DepthSequence s, long bytes)
    {
        var p = SeqAlloc(s, bytes);
        s.Carried.Add((p, bytes));
        return p;
    }

    // ── a batch step ──────────────────────────────────────────────────────────

    private IntPtr _visitBatchHost;     // pinned: MaxBatch tokens, then MaxBatch positions

    private void EnsureVisitBatchHost()
    {
        if (_visitBatchHost == IntPtr.Zero)
        {
            Check(Native.amqe_host_alloc(out _visitBatchHost, 2 * MaxBatch * 4), "host alloc");
        }
    }

    /// <summary>Whether a step's launches run without the host waiting inside it: nothing read back
    /// or uploaded between them (no exit test, tap, calibration, response table or experts read from the container).</summary>
    private bool VisitStepsPlain => !LoopExits && AttentionTap is null && ResidualTap is null && MixerInputTap is null &&
        _gramLayer < 0 && !ReadsExpertsFromDisk && !(_steering is not null && _steerTable != IntPtr.Zero);

    /// <summary>Whether a step's launches can be queued behind another sequence's without the host
    /// waiting in between: one captured graph a sequence, nothing read back or uploaded inside it.</summary>
    private bool VisitStepsQueue => UseGraphs && VisitStepsPlain;

    /// <summary>One token for each of the sequences on the visit path; sequence i's logits are
    /// <see cref="HostLogits"/>(i), each the lone step's to the bit.</summary>
    private void DepthStepBatch(IReadOnlyList<GpuSequence> seqs, ReadOnlySpan<int> tokens)
    {
        int b = seqs.Count;
        if (_visitBatchRefusal is not null)
        {
            throw NotOnVisits("a batch of sequences");
        }
        if (b < 1 || b > MaxBatch || tokens.Length != b)
        {
            throw new ArgumentException($"a step takes 1 to {MaxBatch} sequences, one token each");
        }
        if (seqs.Distinct().Count() != b)
        {
            throw new ArgumentException("a sequence can only step once per pass");
        }
        var vd = _visits!;
        for (int i = 0; i < b; i++)
        {
            Live(seqs[i]);
            if (seqs[i].Depth is null)
            {
                throw new ArgumentException("a sequence of another engine", nameof(seqs));
            }
            if ((uint)tokens[i] >= (uint)_plan.Embedding!.VocabSize)
            {
                throw new ArgumentOutOfRangeException(nameof(tokens), $"token {tokens[i]} is outside the vocabulary of {_plan.Embedding.VocabSize}");
            }
        }
        if (vd.Walk is not null)
        {
            WalkStep(seqs, tokens);   // GpuEngine.WindowMemory.cs: always rows of one pass
            LastBatchLoopPasses = null;
            VisitBatchesTogether++;
            VisitBatchesShared++;
            return;
        }
        EnsureVisitBatchHost();
        if (VisitStepsShare)
        {
            DepthStepShared(seqs, tokens);   // GpuEngine.VisitRows.cs
            return;
        }
        long row = (long)vd.Vocab * 4;
        if (!VisitStepsQueue)
        {
            // Each sequence's own step, waited for: the last row first, so row 0 is written last and stays.
            int[]? passes = LoopExits ? new int[b] : null;
            for (int i = b - 1; i >= 0; i--)
            {
                DepthStep(seqs[i], tokens[i]);
                if (passes is not null)
                {
                    passes[i] = LastLoopPasses;
                }
                if (i > 0)
                {
                    unsafe
                    {
                        Buffer.MemoryCopy((void*)_hostLogits, (void*)(_hostLogits + (nint)(i * row)), row, row);
                    }
                }
            }
            LastBatchLoopPasses = passes;
            VisitBatchesInTurn++;
            _lastRows = b;
            return;
        }
        // Room first (a slot that grows waits for the device and drops its sequence's graph), then any graph
        // not captured yet, with nothing queued on the stream.
        for (int i = 0; i < b; i++)
        {
            DepthRoom(seqs[i], seqs[i].Position + 1L);
        }
        for (int i = 0; i < b; i++)
        {
            if (seqs[i].Depth!.Graph == IntPtr.Zero)
            {
                CaptureDepthStep(seqs[i]);
            }
        }
        IntPtr position = At(vd.W.Tokens, vd.W.Rows);
        for (int i = 0; i < b; i++)
        {
            // Each sequence's token and position from its own host slot: the copies run when the stream reaches them.
            IntPtr hostToken = _visitBatchHost + i * 4, hostPosition = _visitBatchHost + (MaxBatch + i) * 4;
            Marshal.WriteInt32(hostToken, tokens[i]);
            Marshal.WriteInt32(hostPosition, seqs[i].Position);
            Check(Native.amqe_copy_async(_engine, vd.W.Tokens, hostToken, 4, 1), "tokens");
            Check(Native.amqe_copy_async(_engine, position, hostPosition, 4, 1), "position");
            Check(Native.amqe_pass_run(_engine, seqs[i].Depth!.Graph), "step");
            Check(Native.amqe_copy_async(_engine, _hostLogits + (nint)(i * row), vd.Logits, (nuint)row, 2), "logits");
        }
        Check(Native.amqe_sync(_engine), "step");
        foreach (var seq in seqs)
        {
            seq.Position++;
        }
        LastBatchLoopPasses = null;
        VisitBatchesTogether++;
        _lastRows = b;
    }

    /// <summary>Captures the sequence's step graph as <see cref="DepthStep"/> does the first time it runs.</summary>
    private void CaptureDepthStep(GpuSequence seq)
    {
        var s = seq.Depth!;
        Check(Native.amqe_sync(_engine), "capture");
        PrepareDepthSteer(seq);
        Check(Native.amqe_pass_begin(_engine), "capture");
        try
        {
            DepthRecord(s, 1, every: false, seq.Position);
        }
        catch
        {
            if (Native.amqe_pass_end(_engine, out var broken) == 0)
            {
                Native.amqe_pass_free(broken);
            }
            throw;
        }
        Check(Native.amqe_pass_end(_engine, out var pass), "capture");
        s.Graph = pass;
    }

    // ── marks ─────────────────────────────────────────────────────────────────

    private static long RingRowBytes(DepthSlot slot) => slot.Kv.Format switch
    {
        KvF32 => 4L * slot.C,
        KvF16 => 2L * slot.C,
        _ => throw new InvalidOperationException("a windowed slot in NVFP4 rows has no mark"),
    };

    private void SwapDepthMarks(GpuSequence seq)
    {
        var s = seq.Depth!;
        seq.SwapMarks();
        (s.Mark, s.Earlier) = (s.Earlier, s.Mark);
    }

    /// <summary><see cref="Mark"/> on the visit path.</summary>
    private void DepthMarkHere(GpuSequence seq, bool keepEarlier)
    {
        Live(seq);
        var s = seq.Depth!;
        var vd = _visits!;
        keepEarlier &= seq.MarkedAt > 0 && seq.MarkedAt < seq.Position;
        if (keepEarlier)
        {
            SwapDepthMarks(seq);
        }
        else if (seq.EarlierMarkedAt >= seq.Position)
        {
            seq.Earlier!.Forget();
        }
        var m = s.Mark ??= new DepthMark();
        if (s.Walk is not null)
        {
            MarkWalk(s, m);
            seq.MarkedAt = seq.Position;
            return;
        }
        // The carried state: buffers of the mark's own, made again when the sequence's list has changed.
        if (m.Carried.Length != s.Carried.Count || !m.Carried.Select(c => c.Bytes).SequenceEqual(s.Carried.Select(c => c.Bytes)))
        {
            foreach (var (ptr, _) in m.Carried)
            {
                SeqFree(s, ptr);
            }
            m.Carried = s.Carried.Select(c => (SeqAlloc(s, c.Bytes), c.Bytes)).ToArray();
        }
        for (int i = 0; i < m.Carried.Length; i++)
        {
            if (m.Carried[i].Bytes > 0)
            {
                Check(Native.amqe_copy_async(_engine, m.Carried[i].Ptr, s.Carried[i].Ptr, (nuint)m.Carried[i].Bytes, 3), "mark");
            }
        }
        // A windowed slot's rows before the mark: a ring holds its window and a chunk more, so a sequence that
        // reads further than a chunk past the mark has written over them.
        if (m.Rings.Length != s.Slots.Length)
        {
            m.Rings = new (IntPtr, IntPtr, int, int)[s.Slots.Length];
        }
        int at = seq.Position;
        for (int i = 0; i < s.Slots.Length; i++)
        {
            var slot = s.Slots[i];
            if (!slot.Ring || slot.C == 0)
            {
                continue;
            }
            int window = vd.Layers[slot.Layer].Window;
            int n = Math.Min(at, Math.Min(window, slot.Kv.Cap));
            long bytes = RingRowBytes(slot);
            var ring = m.Rings[i];
            if (n > ring.Room)
            {
                SeqFree(s, ring.K);
                SeqFree(s, ring.V);
                ring.Room = Math.Min(window, Math.Max(n, 2 * ring.Room));
                ring.K = SeqAlloc(s, ring.Room * bytes);
                ring.V = SeqAlloc(s, ring.Room * bytes);
            }
            ring.Rows = n;
            m.Rings[i] = ring;
            RingRows(slot, ring.K, ring.V, at - n, n, bytes, save: true);
        }
        Check(Native.amqe_sync(_engine), "mark");
        seq.MarkedAt = at;
    }

    /// <summary>The slot's rows for positions <c>[from, from + n)</c> copied to (or from) a mark's
    /// buffers, where they lie in position order: up to two runs of the ring.</summary>
    private void RingRows(DepthSlot slot, IntPtr k, IntPtr v, long from, int n, long rowBytes, bool save)
    {
        int cap = slot.Kv.Cap;
        for (int done = 0; done < n;)
        {
            int at = (int)((from + done) % cap), run = Math.Min(n - done, cap - at);
            foreach (var (mark, rows) in new[] { (k, slot.Kv.K), (v, slot.Kv.V) })
            {
                IntPtr held = mark + (nint)(done * rowBytes), live = rows + (nint)(at * rowBytes);
                Check(Native.amqe_copy_async(_engine, save ? held : live, save ? live : held, (nuint)(run * rowBytes), 3), save ? "mark" : "rewind");
            }
            done += run;
        }
    }

    /// <summary><see cref="Rewind"/> on the visit path.</summary>
    private void DepthRewind(GpuSequence seq, bool earlier, bool keepLater)
    {
        Live(seq);
        var s = seq.Depth!;
        if (earlier)
        {
            if (seq.EarlierMarkedAt <= 0)
            {
                throw new InvalidOperationException("the sequence has no earlier mark");
            }
            SwapDepthMarks(seq);
            if (!keepLater)
            {
                seq.Earlier!.Forget();
            }
        }
        if (seq.MarkedAt < 0 || s.Mark is not { } m)
        {
            throw new InvalidOperationException("the sequence has no mark");
        }
        if (m.Carried.Length != s.Carried.Count)
        {
            throw new InvalidOperationException("the sequence's carried state changed since its mark");
        }
        if (s.Walk is not null)
        {
            RewindWalk(s, m);
        }
        for (int i = 0; i < m.Carried.Length; i++)
        {
            if (m.Carried[i].Bytes > 0)
            {
                Check(Native.amqe_copy_async(_engine, s.Carried[i].Ptr, m.Carried[i].Ptr, (nuint)m.Carried[i].Bytes, 3), "rewind");
            }
        }
        for (int i = 0; i < s.Slots.Length; i++)
        {
            var slot = s.Slots[i];
            if (slot.Ring && slot.C > 0 && m.Rings[i].Rows > 0)
            {
                RingRows(slot, m.Rings[i].K, m.Rings[i].V, seq.MarkedAt - m.Rings[i].Rows, m.Rings[i].Rows, RingRowBytes(slot), save: false);
            }
        }
        Check(Native.amqe_sync(_engine), "rewind");
        seq.Position = seq.MarkedAt;
        if (earlier && keepLater)
        {
            SwapDepthMarks(seq);
        }
    }

    /// <summary>A sequence starting again holds no mark.</summary>
    private static void DepthForgetMarks(GpuSequence seq)
    {
        seq.MarkedAt = -1;
        seq.Earlier?.Forget();
    }
}
