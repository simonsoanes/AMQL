using System.Security.Cryptography;
using System.Text;
using Amql.Inference;

namespace Amql.Server;

/// <summary>Which conversation a request belongs to, from the headers clients name it in: <c>X-Session-Affinity</c>,
/// else <c>X-Session-Id</c>, else <c>X-Conversation-Id</c>. Only a hash of the value is kept, or sent to a peer.</summary>
internal static class KvSession
{
    private static readonly string[] Names = ["X-Session-Affinity", "X-Session-Id", "X-Conversation-Id"];

    public static string? Of(IHeaderDictionary headers) =>
        Names.Select(n => headers[n].ToString()).FirstOrDefault(v => !string.IsNullOrWhiteSpace(v)) is { } value ? Hash(value) : null;

    public static string Hash(string value) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes("amql-session-1|" + value.Trim())).AsSpan(0, 16));

    public static bool IsHash(string? value) => value is { Length: 32 } && value.All(char.IsAsciiHexDigitLower);
}

// ── Kept sequences their conversation has gone on without (docs/server.md, "Outdated copies") ──────
//
// A conversation taken up again takes its kept sequence with it. One is left behind when the conversation goes on at a
// peer, or from another state, or its history is rewritten. Such a copy is marked passed when a newer one appears, here
// or at a peer, and leaves once it has sat unused for a while: branches that run side by side keep each their own.

internal sealed partial class BatchScheduler
{
    /// <summary>How long a passed copy must have been unused before it leaves.</summary>
    internal static TimeSpan PassedAfter = TimeSpan.FromMinutes(2);

    /// <summary>Branches of a conversation that stay when others are newer: calls beside the main one, or its retry.</summary>
    private const int BranchesKept = 2;

    /// <summary>A newer branch counts against an older one only at this share of its length: a short call under the same
    /// conversation never costs the long one.</summary>
    private const int LengthShare = 4;

    /// <summary>Kept sequences dropped because their conversation went on without them.</summary>
    public long PassedDropped;

    private sealed class KeptTag
    {
        public string? Session;
        public bool Passed;
    }

    private static readonly KeptTag NoTag = new();
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<GpuSequence, KeptTag> _tags = new();

    private KeptTag TagOf(GpuSequence seq) => _tags.TryGetValue(seq, out var tag) ? tag : NoTag;

    /// <summary>For tests: the last mark of each kept copy, and whether its conversation has gone on without it.</summary>
    internal (int MarkedAt, bool Passed)[] KeptCopies => _keptView.GroupBy(k => k.Held).Select(g => (g.Max(k => k.MarkedAt), g.First().Passed)).ToArray();

    /// <summary>What a kept copy is measured against: another here, or a peer's.</summary>
    private readonly record struct Newer(int[] Held, int MarkedAt, string? Session, DateTime UsedAt);

    /// <summary>The sequence that leaves first when memory is needed: a passed one, else the least recently used.</summary>
    private GpuSequence NextOut() => _free.FirstOrDefault(s => TagOf(s).Passed) ?? _free[0];

    /// <summary>A sequence just kept: names its conversation, and marks the copies that conversation leaves behind. One
    /// <paramref name="partial"/>, from a request given up while its prompt was read, leaves only those it holds whole.</summary>
    private void Tag(GpuSequence seq, string? session, bool partial = false)
    {
        _tags.AddOrUpdate(seq, new KeptTag { Session = session });
        if (!_held.TryGetValue(seq, out var held))
        {
            return;
        }
        MarkPassed(new Newer(held, seq.MarkedAt, partial ? null : session, _usedAt[seq]), seq, seq.Extended, GpuEngine.LoraOf(seq), seq.Passes, GpuEngine.ExpertLimitOf(seq), []);
    }

    private void MarkPassed(Newer by, GpuSequence? self, bool extended, DeviceLora? lora, int passes, ExpertLimit? limit, IReadOnlyList<(int Mark, DateTime UsedAt)> elsewhere)
    {
        bool Comparable(GpuSequence s) => s != self && s.Extended == extended && s.Passes == passes && ReferenceEquals(GpuEngine.LoraOf(s), lora) && GpuEngine.ExpertLimitOf(s) == limit && _held.ContainsKey(s);
        foreach (var old in _free.Where(Comparable).ToList())
        {
            var tag = TagOf(old);
            if (!tag.Passed && _usedAt[old] <= by.UsedAt && Covers(by, _held[old], old, tag, self is null) && !OpensOthers(old))
            {
                Pass(old, tag);
            }
        }
        if (by.Session is null)
        {
            return;
        }
        // The conversation's branches, the newest first: those past the first few have been left.
        var branches = _free.Where(s => s.Extended == extended && s.Passes == passes && ReferenceEquals(GpuEngine.LoraOf(s), lora) && GpuEngine.ExpertLimitOf(s) == limit && TagOf(s) is { Passed: false } t && t.Session == by.Session && _held.ContainsKey(s)).ToList();
        foreach (var old in branches)
        {
            bool Counts(int mark, DateTime usedAt) => usedAt > _usedAt[old] && (long)mark * LengthShare >= old.MarkedAt;
            int newer = branches.Count(s => s != old && Counts(s.MarkedAt, _usedAt[s])) + elsewhere.Count(e => Counts(e.Mark, e.UsedAt));
            if (newer >= BranchesKept && !OpensOthers(old))
            {
                Pass(old, TagOf(old));
            }
        }
    }

    private void Pass(GpuSequence seq, KeptTag tag)
    {
        if (ReferenceEquals(tag, NoTag))
        {
            _tags.AddOrUpdate(seq, tag = new KeptTag());
        }
        tag.Passed = true;
    }

    /// <summary>Whether what goes on from <paramref name="old"/> goes on from the newer copy as well: that holds all the
    /// old one does up to its mark or, in the same conversation, up to the mark before its newest message, which many
    /// clients write anew every turn. A peer's copy at the very same mark does not count, or each would drop its own.</summary>
    private static bool Covers(Newer by, int[] held, GpuSequence old, KeptTag tag, bool elsewhere)
    {
        int agrees = by.Held.AsSpan(0, Math.Min(by.Held.Length, by.MarkedAt)).CommonPrefixLength(held);
        return (agrees >= old.MarkedAt || (by.Session is not null && by.Session == tag.Session && old.EarlierMarkedAt > 0 && agrees >= old.EarlierMarkedAt)) &&
               by.MarkedAt >= old.MarkedAt + (elsewhere ? 1 : 0);
    }

    /// <summary>Whether another conversation could start from this copy and from no other: it has a mark at the end of
    /// its system block, which conversations share.</summary>
    private bool OpensOthers(GpuSequence seq)
    {
        var held = _held[seq];
        int block = PrefixBoundary.At(held, _turnStart, _userRole);
        foreach (int at in new[] { seq.MarkedAt, seq.EarlierMarkedAt })
        {
            if (at >= MarkSpan && at <= block && !_free.Any(s => s != seq && !TagOf(s).Passed && s.Extended == seq.Extended &&
                (s.MarkedAt == at || s.EarlierMarkedAt == at) && s.Passes == seq.Passes && ReferenceEquals(GpuEngine.LoraOf(s), GpuEngine.LoraOf(seq)) &&
                GpuEngine.ExpertLimitOf(s) == GpuEngine.ExpertLimitOf(seq) &&
                _held.TryGetValue(s, out var other) && other.Length >= at && other.AsSpan(0, at).SequenceEqual(held.AsSpan(0, at))))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Releases the passed copies nothing has used for <see cref="PassedAfter"/>.</summary>
    private void DropPassed()
    {
        var cutoff = DateTime.UtcNow - PassedAfter;
        foreach (var seq in _free.Where(s => TagOf(s).Passed && _usedAt[s] <= cutoff).ToList())
        {
            Evict(seq, "its conversation has gone on without it", page: false);
            PassedDropped++;
        }
    }

    /// <summary>A kept sequence is taken up by a reply, at one of its marks. Inside a device turn.</summary>
    private void TakeKept(GpuSequence seq, int at, out CopyDraftIndex? context)
    {
        Wake(seq, 0);
        _free.Remove(seq);
        _usedAt.Remove(seq);
        PublishKept();
        _copyIndexes.Remove(seq, out context);
        _engine.Rewind(seq, earlier: at != seq.MarkedAt);
    }

    /// <summary>After a reply: the peers hear how far its conversation has come, so that they let go of what it left
    /// there. Nobody waits for it.</summary>
    private void TellPeers(GpuSequence kept, string? session)
    {
        if (_peers is not { Any: true } peers || kept.MarkedAt < KvPeers.LeastGain || !PlainState(kept) ||
            !_free.Contains(kept) || !_held.TryGetValue(kept, out var held) || PeerKey is not { } key)
        {
            return;
        }
        var now = DateTime.UtcNow;
        var newest = session is null ? [] : _free.Where(s => TagOf(s) is { Passed: false } t && t.Session == session)
            .OrderByDescending(s => _usedAt[s]).Take(BranchesKept).Select(s => (s.MarkedAt, now - _usedAt[s])).ToList();
        var tokens = held[..Math.Min(held.Length, kept.MarkedAt)];
        bool extended = kept.Extended;
        _ = Task.Run(() => peers.PassedAsync(key, tokens, session, newest, extended));
    }

    /// <summary>A peer's conversation has come this far.</summary>
    internal Task PassedAtPeerAsync(string key, int[] tokens, string? session, IReadOnlyList<(int Mark, TimeSpan Age)> newest, bool extended, CancellationToken cancel) =>
        WithKeptAsync(() =>
        {
            if (_weightsChanged || PeerKey != key)
            {
                return;
            }
            var now = DateTime.UtcNow;
            MarkPassed(new Newer(tokens, tokens.Length, session, now), null, extended, null, 1, null, newest.Select(n => (n.Mark, now - n.Age)).ToList());
            PublishKept();
        }, cancel);
}
