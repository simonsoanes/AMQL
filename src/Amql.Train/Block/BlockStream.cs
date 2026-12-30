using Amql.Safetensors;

namespace Amql.Train.Block;

/// <summary>
/// One sequence made for training a block drafter: its tokens, the taps the model gave at every
/// position (BF16, as the drafter's projection reads them), the model's own top token at every
/// position when the tokens are not the model's greedy choices, and the positions a block may
/// start from that training has not used yet.
/// </summary>
public sealed class BlockSequence
{
    public required int[] Tokens { get; init; }

    /// <summary>[tokens, taps × hidden] as BF16.</summary>
    public required ushort[] Taps { get; init; }

    /// <summary>See <see cref="BlockExample.Predicted"/>; null for a greedy reply.</summary>
    public int[]? Predicted { get; init; }

    /// <summary>[tokens, hidden] as BF16: the model's final-normed hidden state at each position, for the
    /// distributional losses (<see cref="BlockExample.Hidden"/>); null when the source was not asked to keep it.</summary>
    public ushort[]? Hidden { get; init; }

    /// <summary>Where the source came from ("greedy", "text"), for the log.</summary>
    public required string Source { get; init; }

    /// <summary>The index of the data record it was made from (<see cref="BlockProducerCursor"/>); -1 when the producer
    /// keeps no place.</summary>
    public long Record { get; set; } = -1;

    /// <summary>Anchor positions not yet drawn, in a random order.</summary>
    internal List<int> Unused { get; } = [];

    /// <summary>Anchors not yet drawn.</summary>
    public int AnchorsLeft => Unused.Count;

    public long Bytes => Tokens.LongLength * 4 + Taps.LongLength * 2 + (Predicted?.LongLength ?? 0) * 4 + (Hidden?.LongLength ?? 0) * 2;

    /// <summary>Anchors from <paramref name="from"/> to the last position with a block's tokens after it,
    /// shuffled, <paramref name="share"/> of them kept (at least one); each is drawn once.</summary>
    public BlockSequence WithAnchors(int from, int block, Random rng, double share = 1.0)
    {
        int first = Math.Max(1, from), last = Tokens.Length - block;
        for (int s = first; s <= last; s++)
        {
            Unused.Add(s);
        }
        for (int i = Unused.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (Unused[i], Unused[j]) = (Unused[j], Unused[i]);
        }
        if (share < 1.0 && Unused.Count > 1)
        {
            int keep = Math.Max(1, (int)Math.Ceiling(Unused.Count * share));
            Unused.RemoveRange(keep, Unused.Count - keep);
        }
        return this;
    }

    /// <summary>An example of up to <paramref name="count"/> of the unused anchors (they are used up).</summary>
    public BlockExample Take(int count, int tapWidth)
    {
        int n = Math.Min(count, Unused.Count);
        var anchors = Unused.GetRange(Unused.Count - n, n).OrderBy(x => x).ToArray();
        Unused.RemoveRange(Unused.Count - n, n);
        return new BlockExample { Tokens = Tokens, Taps = Widen(Taps), Anchors = anchors, Predicted = Predicted, Hidden = Hidden is null ? null : Widen(Hidden) };
    }

    /// <summary>The same sequence with the given anchors (held-out sets keep theirs).</summary>
    public BlockExample With(int[] anchors) =>
        new() { Tokens = Tokens, Taps = Widen(Taps), Anchors = anchors, Predicted = Predicted, Hidden = Hidden is null ? null : Widen(Hidden) };

    private static float[] Widen(ushort[] values)
    {
        var bytes = new byte[values.LongLength * 2];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return BitPattern.WidenToF32(Dtype.BF16, bytes);
    }
}

/// <summary>
/// The sequences a block drafter trains from, held in host memory under a size limit: training draws
/// anchors from the oldest sequences first, each anchor once, and a sequence whose anchors are all
/// drawn is dropped. When the limit is reached, the oldest sequence goes first, drawn or not.
/// Nothing is written to disk. Not thread-safe: the producer and the trainer take turns.
/// </summary>
public sealed class BlockStream(long limitBytes, int tapWidth)
{
    private readonly LinkedList<BlockSequence> _held = new();

    public long Bytes { get; private set; }

    /// <summary>Sequences held (each with anchors not yet drawn).</summary>
    public int Held => _held.Count;

    /// <summary>The size limit: past it, the oldest sequence goes.</summary>
    public long LimitBytes => limitBytes;

    /// <summary>Anchors waiting to be drawn.</summary>
    public long Waiting { get; private set; }

    /// <summary>Sequences added, their tokens, and anchors drawn, since the stream was made.</summary>
    public long Sequences { get; private set; }
    public long Tokens { get; private set; }
    public long Drawn { get; private set; }

    /// <summary>Anchors dropped undrawn because the limit was reached.</summary>
    public long Dropped { get; private set; }

    /// <summary>Tokens added by source.</summary>
    public Dictionary<string, long> TokensBySource { get; } = new(StringComparer.Ordinal);

    /// <summary>Carries on the counts of a run resumed from its saved progress (<see cref="BlockRunProgress"/>): what
    /// the stream held then is gone, but the tokens made and anchors drawn go on from there.</summary>
    public void Restore(long sequences, long tokens, long drawn, long dropped, IReadOnlyDictionary<string, long> bySource)
    {
        Sequences = sequences;
        Tokens = tokens;
        Drawn = drawn;
        Dropped = dropped;
        TokensBySource.Clear();
        foreach (var (k, v) in bySource)
        {
            TokensBySource[k] = v;
        }
    }

    /// <summary>What a save rewinds to (<see cref="BlockProducerCursor"/>): the oldest record index among the sequences
    /// held, and the tokens and sequences those held sequences added (made again after a resume, so taken off the saved
    /// counts). Record is -1 when nothing is held or a held sequence keeps no record.</summary>
    public (long Record, long Sequences, long Tokens, Dictionary<string, long> TokensBySource) HeldSince()
    {
        long record = long.MaxValue, tokens = 0;
        var bySource = new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (var s in _held)
        {
            if (s.Record < 0)
            {
                return (-1, 0, 0, new Dictionary<string, long>(StringComparer.Ordinal));
            }
            record = Math.Min(record, s.Record);
            tokens += s.Tokens.Length;
            bySource[s.Source] = bySource.GetValueOrDefault(s.Source) + s.Tokens.Length;
        }
        return _held.Count == 0 ? (-1, 0, 0, bySource) : (record, _held.Count, tokens, bySource);
    }

    public void Add(BlockSequence s)
    {
        _held.AddLast(s);
        Bytes += s.Bytes;
        Waiting += s.Unused.Count;
        Sequences++;
        Tokens += s.Tokens.Length;
        TokensBySource[s.Source] = TokensBySource.GetValueOrDefault(s.Source) + s.Tokens.Length;
        while (Bytes > limitBytes && _held.Count > 1)
        {
            var old = _held.First!.Value;
            _held.RemoveFirst();
            Bytes -= old.Bytes;
            Waiting -= old.Unused.Count;
            Dropped += old.Unused.Count;
        }
    }

    /// <summary>Up to <paramref name="count"/> whole sequences, each with every anchor it has not given yet, from the
    /// oldest on; each is then dropped.</summary>
    public List<BlockExample> DrawSequences(int count)
    {
        var examples = new List<BlockExample>();
        var node = _held.First;
        while (examples.Count < count && node is not null)
        {
            var next = node.Next;
            var s = node.Value;
            if (s.Unused.Count > 0)
            {
                var ex = s.Take(s.Unused.Count, tapWidth);
                Waiting -= ex.Anchors.Length;
                Drawn += ex.Anchors.Length;
                examples.Add(ex);
            }
            _held.Remove(node);
            Bytes -= s.Bytes;
            node = next;
        }
        return examples;
    }

    /// <summary>Examples whose anchors add up to <paramref name="anchors"/> (fewer when the stream holds fewer):
    /// at most <paramref name="perSequence"/> from each sequence, from the oldest sequences on, so a step mixes
    /// several sequences.</summary>
    public List<BlockExample> Draw(int anchors, int perSequence)
    {
        var examples = new List<BlockExample>();
        var node = _held.First;
        while (anchors > 0 && node is not null)
        {
            var next = node.Next;
            var s = node.Value;
            if (s.Unused.Count > 0)
            {
                var ex = s.Take(Math.Min(anchors, perSequence), tapWidth);
                anchors -= ex.Anchors.Length;
                Waiting -= ex.Anchors.Length;
                Drawn += ex.Anchors.Length;
                examples.Add(ex);
            }
            if (s.Unused.Count == 0)
            {
                _held.Remove(node);
                Bytes -= s.Bytes;
            }
            node = next;
        }
        return examples;
    }
}
