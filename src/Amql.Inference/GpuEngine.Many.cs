using System.Runtime.InteropServices;

namespace Amql.Inference;

// ── several prompts in one pass ──────────────────────────────────────────────
//
// A chunk can hold rows of several sequences, each sequence's rows together
// (a segment). What reads one row at a time (projections, norms, the routed
// experts, the gated residual) runs once over every row of the chunk; what
// reads a sequence's history (attention, the indexer, Gated DeltaNet, the
// n-gram hash and convolution) runs per segment, over that sequence's cache
// and state. The experts are where this pays: each gets the rows of every
// prompt at once.

public sealed partial class GpuEngine
{
    // The chunk's segments while a pass over several sequences runs: sequence s's rows
    // are rows [_segStart[s], _segStart[s] + _segRows[s]) of the chunk. Null otherwise.
    private int[]? _segStart, _segRows;

    /// <summary>Whether the pass runs a sequence per segment (several prompts at once).</summary>
    private bool Segmented => _segRows is not null;

    /// <summary>The first row of sequence <paramref name="s"/>'s segment (0 in a one-sequence pass).</summary>
    private int SegAt(int s) => _segStart?[s] ?? 0;

    /// <summary>Sequence <paramref name="s"/>'s rows in the pass (all of them in a one-sequence pass).</summary>
    private int SegRows(int s, int rows) => _segRows?[s] ?? rows;

    /// <summary>Passes over several prompts at once, since the start (for tests and status).</summary>
    public long SharedPrefillPasses { get; private set; }

    /// <summary>
    /// Why <see cref="PrefillMany"/> reads these sequences one at a time rather than
    /// together, or null when it can read them in shared passes.
    /// </summary>
    private string? SharedRefusal(IReadOnlyList<GpuSequence> seqs, IReadOnlyList<int[]> prompts)
    {
        if (seqs.Count < 2)
        {
            return "one sequence";
        }
        if (seqs.Count > MaxBatch)
        {
            return $"more than {MaxBatch} sequences";
        }
        if (_visits is not null || _shard is not null)
        {
            return "a looped or distributed model";
        }
        if (QueryProbe is not null || BlockListProbe is not null || SelectionProbe is not null || RoutingTap is not null || _massOut != IntPtr.Zero ||
            ResidualTap is not null || MixerInputTap is not null || _keepHidden || _allHidden is not null || _gramLayer >= 0)
        {
            return "a probe, tap or kept hidden state";
        }
        if (seqs.Distinct().Count() != seqs.Count)
        {
            return "a sequence given twice";
        }
        for (int s = 0; s < seqs.Count; s++)
        {
            if (seqs[s].Images is not null || prompts[s].Any(t => t < 0))
            {
                return "an image";
            }
        }
        return null;
    }

    /// <summary>
    /// Reads each sequence's prompt from its position, as <see cref="Prefill(GpuSequence, ReadOnlySpan{int})"/>
    /// does for one, and returns each one's last row's logits. Chunks are shared: the shortest
    /// prompts go first, so a short request is not held behind a long one, and every chunk holds
    /// up to the engine's prompt chunk of rows from as many sequences as fit. Where shared passes
    /// are not available (see <see cref="SharedRefusal"/>) they are read one after another.
    /// <paramref name="read"/> is told after each pass how many of each sequence's tokens it took.
    /// </summary>
    public float[][] PrefillMany(IReadOnlyList<GpuSequence> seqs, IReadOnlyList<int[]> prompts, Action<int, int>? read = null)
        => PrefillMany(seqs, prompts, true, read);

    /// <summary>Pass false for shared prefixes whose logits will never be read.</summary>
    public float[][] PrefillMany(IReadOnlyList<GpuSequence> seqs, IReadOnlyList<int[]> prompts, bool produceLogits,
        Action<int, int>? read = null)
    {
        if (seqs.Count != prompts.Count)
        {
            throw new ArgumentException("one prompt per sequence");
        }
        using var four = FourBit(PromptFourBit);   // GpuEngine.Split.cs
        var result = new float[seqs.Count][];
        if (SharedRefusal(seqs, prompts) is not null)
        {
            for (int s = 0; s < seqs.Count; s++)
            {
                result[s] = PrefillCore(seqs[s], prompts[s], produceLogits, null);
                read?.Invoke(s, prompts[s].Length);
            }
            return result;
        }
        foreach (var seq in seqs)
        {
            Live(seq);
        }
        if (prompts.Any(p => p.Length == 0))
        {
            throw new ArgumentException("prefill requires at least one token", nameof(prompts));
        }
        for (int s = 0; _plan.ReadsWhole && s < seqs.Count; s++)
        {
            CheckWhole(seqs[s], prompts[s].Length);
        }
        var done = new int[seqs.Count];
        var order = Enumerable.Range(0, seqs.Count).OrderBy(s => prompts[s].Length).ToArray();
        while (true)
        {
            // The pass: from the shortest remaining prompt on, as many rows of each as fit.
            var members = new List<int>();
            var take = new List<int>();
            int budget = _chunkRows;
            foreach (int s in order)
            {
                int left = prompts[s].Length - done[s];
                if (left == 0 || budget == 0)
                {
                    continue;
                }
                if (_plan.ReadsWhole && left > budget)
                {
                    break;   // never part of a prompt; the rest are longer still
                }
                int n = Math.Min(left, budget);
                members.Add(s);
                take.Add(n);
                budget -= n;
            }
            if (members.Count == 0)
            {
                break;
            }
            if (members.Count == 1)
            {
                // One sequence left: its own pass, as a single prefill reads it.
                int s = members[0];
                bool last = done[s] + take[0] == prompts[s].Length;
                result[s] = PrefillCore(seqs[s], prompts[s].AsSpan(done[s], take[0]), produceLogits && last, null);
                done[s] += take[0];
                read?.Invoke(s, take[0]);
                continue;
            }
            if (LoopOrder(members.Select(s => seqs[s]).ToArray(), out var looped) is not null && looped is not null)
            {
                (members, take) = (looped.Select(j => members[j]).ToList(), looped.Select(j => take[j]).ToList());   // most passes first
            }
            // The head (and the vocabulary-wide download) only when a prompt ends here.
            bool closes = produceLogits && members.Select((s, j) => done[s] + take[j] == prompts[s].Length).Any(c => c);
            var logits = SharedPass(members.Select(s => seqs[s]).ToArray(),
                members.Select((s, j) => prompts[s].AsSpan(done[s], take[j]).ToArray()).ToArray(), closes);
            for (int j = 0; j < members.Count; j++)
            {
                int s = members[j];
                done[s] += take[j];
                read?.Invoke(s, take[j]);
                if (done[s] == prompts[s].Length)
                {
                    result[s] = produceLogits ? logits[j] : [];
                }
            }
        }
        return result;
    }

    /// <summary>One pass over a segment of each sequence: its tokens at its position.
    /// Returns each sequence's last row's logits when <paramref name="head"/> (a prompt
    /// ends in this pass); null rows otherwise, which no caller reads.</summary>
    private float[][] SharedPass(GpuSequence[] seqs, int[][] tokens, bool head)
    {
        int count = seqs.Length, rows = 0;
        var start = new int[count];
        var segRows = new int[count];
        for (int s = 0; s < count; s++)
        {
            start[s] = rows;
            segRows[s] = tokens[s].Length;
            rows += segRows[s];
        }
        if (rows > _chunkRows)
        {
            throw new ArgumentException($"a pass holds {_chunkRows} rows, not {rows}");
        }
        for (int s = 0; s < count; s++)
        {
            var seq = seqs[s];
            ChooseRope(seq, segRows[s]);
            if (EnsureKv(seq, seq.Position + segRows[s]))
            {
                _graphReady = false;   // the captured decode graph holds the old cache addresses
            }
            Slide(seq, segRows[s]);
        }
        var ids = new int[rows];
        for (int s = 0; s < count; s++)
        {
            tokens[s].CopyTo(ids, start[s]);
        }
        var handle = GCHandle.Alloc(ids, GCHandleType.Pinned);
        try
        {
            Check(Native.amqe_upload(_engine, _tokens, handle.AddrOfPinnedObject(), (nuint)(rows * 4)), "tokens");
        }
        finally
        {
            handle.Free();
        }
        _segStart = start;
        _segRows = segRows;
        _tapping = _block is not null;
        SeeWhole(start, segRows);
        try
        {
            using var few = FewRows(rows);
            Forward(seqs, rows, head, unread: !head);
            for (int s = 0; _tapping && s < count; s++)
            {
                BlockCatchUp(seqs[s], start[s], seqs[s].Position, segRows[s]);
            }
        }
        finally
        {
            _tapping = false;
            _segStart = _segRows = null;
        }
        Check(Native.amqe_sync(_engine), "shared prefill");
        var logits = new float[count][];
        if (head)
        {
            var all = new float[(long)count * Scored];
            Download(all, _logits);
            for (int s = 0; s < count; s++)
            {
                logits[s] = all.AsSpan(s * Scored, Scored).ToArray();
            }
        }
        for (int s = 0; s < count; s++)
        {
            var seq = seqs[s];
            seq.Position += segRows[s];
            if (_block is null)
            {
                seq.MtpValid = false;   // the drafter did not see these rows: it drafts again after a reset or rewind
            }
            seq.VerifyRows = 0;
        }
        SharedPrefillPasses++;
        return logits;
    }

    /// <summary>In a segmented pass: each sequence's last row of <c>_x</c>, gathered in
    /// order into <paramref name="into"/> ([sequences x residual width]) for the head.</summary>
    private void GatherLastRows(int count, IntPtr into)
    {
        long width = (long)_resWidth * 4;
        for (int s = 0; s < count; s++)
        {
            long last = _segStart![s] + _segRows![s] - 1;
            Check(Native.amqe_copy_async(_engine, into + (nint)(s * width), _x + (nint)(last * width), (nuint)width, 3), "last rows");
        }
    }
}
