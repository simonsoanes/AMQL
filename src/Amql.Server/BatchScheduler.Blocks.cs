using Amql.Inference;

namespace Amql.Server;

// Conversations that wait for their next turn and begin alike (a system prompt, tools, an earlier part of the same
// conversation) hold the rows they have in common once (GpuEngine.Blocks.cs). Rows are moved while no reply runs, one
// sequence at a time; a conversation taken up again gets caches of its own back first.
internal sealed partial class BatchScheduler
{
    /// <summary>Set false (<c>--no-kv-share</c>) to leave every kept conversation in caches of its own.</summary>
    internal static bool ShareKept = true;

    /// <summary>How long a conversation waits before its rows are moved: one that goes on at once keeps its caches.</summary>
    internal static TimeSpan ShareAfter = TimeSpan.FromSeconds(20);

    /// <summary>Fewer common tokens, or less room to free, than this are not worth the copy when the conversation goes on.</summary>
    internal static int ShareTokens = 4096;
    internal static long ShareSlack = 256L << 20;

    // Those that could not be moved where they stand: not tried again until their next turn.
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<GpuSequence, object> _unshared = new();

    private void ShareRows()
    {
        if (!ShareKept || _free.Count == 0 || Volatile.Read(ref s_working) > 0 || _waiting.Count > 0 || Volatile.Read(ref _helping) != 0 || !_engine.CanPack)
        {
            return;
        }
        var before = DateTime.UtcNow - ShareAfter;
        foreach (var seq in _free)
        {
            if (seq.IsPacked || _usedAt[seq] > before || _unshared.TryGetValue(seq, out _) || !_held.TryGetValue(seq, out var tokens) ||
                (_engine.SlackBytes(seq) < ShareSlack && !_free.Any(o => o != seq && _held.TryGetValue(o, out var other) &&
                    Math.Min(tokens.AsSpan().CommonPrefixLength(other), Math.Min(seq.MarkedAt, o.MarkedAt)) >= ShareTokens)))
            {
                continue;
            }
            long start = System.Diagnostics.Stopwatch.GetTimestamp(), bytes = _engine.DeviceBytes(seq);
            if (!Device(() => _engine.Pack(seq, tokens)))
            {
                _unshared.AddOrUpdate(seq, this);
                continue;
            }
            var (blocks, held, unshared) = _engine.SharedBlocks;
            _log?.Invoke($"kv: moved {seq.MarkedAt} tokens to shared blocks in {System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms " +
                $"({KvPeers.Mb(bytes)} before); {blocks} blocks of {KvPeers.Mb(held)} stand for {KvPeers.Mb(unshared)}");
            PublishKept();
            return;   // one at a time: a request may be waiting
        }
    }

    /// <summary>Caches of its own for a kept sequence that is taken up, with room for <paramref name="positions"/>
    /// positions; other kept ones leave for it when there is no memory.</summary>
    private void Wake(GpuSequence seq, int positions)
    {
        _unshared.Remove(seq);
        if (!seq.IsPacked)
        {
            return;
        }
        int place = _free.IndexOf(seq);
        _free.Remove(seq);   // not one of those that leave
        try
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            Reserve(seq, Math.Max(positions, seq.MarkedAt + 1), seq.MarkedAt + 1);
            _log?.Invoke($"kv: {seq.MarkedAt} tokens back from shared blocks in {System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms");
        }
        finally
        {
            _free.Insert(Math.Min(Math.Max(place, 0), _free.Count), seq);
        }
    }
}
