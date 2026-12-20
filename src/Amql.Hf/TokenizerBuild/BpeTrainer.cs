using System.Runtime.InteropServices;
using System.Text;
using Amql.Hf.Tokenizers;

namespace Amql.Hf.TokenizerBuild;

/// <summary>One merge as it was made: the two tokens joined (ids), the pair's count when it was
/// chosen, how many joins it made (fewer than the count where the pair overlaps itself, "aaa"), and
/// the corpus's token count after it.</summary>
public readonly record struct BpeMerge(int Left, int Right, long Count, long Applied, long TokensAfter);

/// <summary>The rules a merge must pass, from the level and its limits.</summary>
public sealed record BpeRules(TokenizerLevel Level, int MaxTokenBytes, int MaxWordBytes, int MaxWords, int MinCount);

/// <summary>
/// Byte-level BPE training over distinct units (pieces of the split, or at the phrases level the
/// runs between hard splitters) with their counts. Pair counts are updated where a merge changes
/// them, and the next merge comes from a priority queue with lazy invalidation: the pair with the
/// highest count, the lowest (left id, right id) among equals, that the rules allow.
///
/// A merge is applied to every occurrence of the pair, left to right, which is exactly what the
/// encoder does when it applies the merges in rank order; so the token count kept here is the count
/// <see cref="HfTokenizer"/> gives on the same text (tested).
/// </summary>
public sealed class BpeTrainer
{
    private readonly TokenizerLayout _layout;
    private readonly BpeUnits _pieces;
    private BpeUnits? _segmentUnits;
    private readonly HfTokenizer? _softSplit;
    private readonly long _addedTokens;
    private readonly long _addedBytes;

    // Tokens: id → byte-level text, and back.
    private readonly List<string> _repr = [];
    private readonly Dictionary<string, int> _idOf = new(StringComparer.Ordinal);
    private readonly List<BpeMerge> _merges = [];
    private readonly HashSet<string> _banned = new(StringComparer.Ordinal);

    // Units: a flat array of token ids, each unit a slice that shrinks as it merges.
    private BpeUnits _units = null!;
    private int[] _tok = [];
    private int[] _start = [];
    private int[] _len = [];
    private int[] _stamp = [];
    private int _stampValue;

    private Dictionary<long, long> _pairs = new();
    private Dictionary<long, List<int>> _where = new();
    private PriorityQueue<long, (long NegCount, long Key)> _queue = new();
    private HashSet<long> _blocked = [];
    private readonly Dictionary<long, long> _delta = new();
    private bool _silent;

    // Token counts on the corpus, for the entropy and the whole-word coverage.
    private readonly List<long> _tokCount = [];
    private double _sumNLogN;
    private long _coveredBytes;
    private long _unitTokens;
    private readonly List<HfTokenizer.PreToken> _scratch = [];

    public BpeTrainer(TokenizerLayout layout, BpeUnits pieces, long addedTokens, long addedBytes, HfTokenizer? softSplit, BpeRules rules)
    {
        _layout = layout;
        _pieces = pieces;
        _softSplit = softSplit;
        _addedTokens = addedTokens;
        _addedBytes = addedBytes;
        Rules = rules;
        foreach (var a in layout.Added)
        {
            _repr.Add(a.Content);
            _idOf[a.Content] = a.Id;
        }
        for (int b = 0; b < 256; b++)
        {
            string r = ByteLevel.CharFor((byte)b).ToString();
            _repr.Add(r);
            _idOf[r] = layout.ByteId((byte)b);
        }
        Reset(pieces, segments: false);
    }

    // ── what the trainer knows ───────────────────────────────────────────

    public TokenizerLayout Layout => _layout;
    public BpeRules Rules { get; private set; }
    public int BaseVocab => _layout.BaseVocab;
    public int Vocab => BaseVocab + _merges.Count;
    public IReadOnlyList<BpeMerge> Merges => _merges;

    /// <summary>Tokens the corpus encodes to at the current size (added tokens included).</summary>
    public long Tokens => _unitTokens + _addedTokens;

    /// <summary>Tokens the corpus encodes to with no merges: one per byte, one per added token.</summary>
    public long BaseTokens => _pieces.Bytes + _addedTokens;

    /// <summary>UTF-8 bytes of the corpus.</summary>
    public long Bytes => _pieces.Bytes + _addedBytes;

    /// <summary>Whether the units are the runs between hard splitters (the phrases level).</summary>
    public bool UsesSegments { get; private set; }

    /// <summary>The number of merges made before the units became segments; null while they are
    /// pieces. A tokenizer of more merges than this uses the phrase split.</summary>
    public int? SegmentsFrom { get; private set; }

    public IReadOnlyCollection<string> Banned => _banned;

    /// <summary>The pre-tokenizer of the phrases level (hard splitters only), for checking a pin.</summary>
    public HfTokenizer? PhraseSplit { get; set; }

    public string Repr(int id) => _repr[id];

    public byte[] TokenBytes(int id) => id < _layout.FirstByteId
        ? Encoding.UTF8.GetBytes(_repr[id])
        : ByteLevel.DecodeToBytes(_repr[id]);

    /// <summary>A token as text (bytes that do not form whole characters show as U+FFFD).</summary>
    public string TokenText(int id) => Encoding.UTF8.GetString(TokenBytes(id));

    public int? IdOfRepr(string repr) => _idOf.TryGetValue(repr, out int id) ? id : null;

    /// <summary>The merges as byte-level strings, the first <paramref name="count"/> of them (all by default).</summary>
    public List<(string Left, string Right)> MergeReprs(int? count = null)
    {
        int n = Math.Min(count ?? _merges.Count, _merges.Count);
        var list = new List<(string, string)>(n);
        for (int i = 0; i < n; i++)
        {
            list.Add((_repr[_merges[i].Left], _repr[_merges[i].Right]));
        }
        return list;
    }

    /// <summary>The tokens' unigram entropy in bits per byte of the corpus.</summary>
    public double EntropyBitsPerByte
    {
        get
        {
            double n = _unitTokens;
            if (n <= 0 || Bytes <= 0)
            {
                return 0;
            }
            double nats = Math.Log(n) - _sumNLogN / n;
            return nats / Math.Log(2) * n / Bytes;
        }
    }

    /// <summary>The share of the corpus's bytes in pieces of the split that are one token; null at the
    /// phrases level (the units are then the runs between hard splitters, not pieces).</summary>
    public double? WordCoverage => UsesSegments ? null : _pieces.Bytes > 0 ? (double)_coveredBytes / _pieces.Bytes : 0;

    public int LongestTokenBytes
    {
        get
        {
            int longest = 1;
            for (int id = BaseVocab; id < _repr.Count; id++)
            {
                longest = Math.Max(longest, _repr[id].Length);
            }
            return longest;
        }
    }

    // ── rules ────────────────────────────────────────────────────────────

    /// <summary>New rules for the merges from here on. Tokens already made stay.</summary>
    public void SetRules(BpeRules rules)
    {
        Rules = rules;
        foreach (long key in _blocked)
        {
            if (_pairs.TryGetValue(key, out long c) && c > 0)
            {
                _queue.Enqueue(key, (-c, key));
            }
        }
        _blocked.Clear();
    }

    private bool Allowed(string merged)
    {
        if (_banned.Contains(merged))
        {
            return false;
        }
        int len = merged.Length;
        switch (Rules.Level)
        {
            case TokenizerLevel.Bytes:
                return false;
            case TokenizerLevel.Characters:
                return InsideOneScalar(merged);
            case TokenizerLevel.Subwords:
                return len <= Rules.MaxTokenBytes && (!UsesSegments || SoftPieces(merged, out _) == 1);
            case TokenizerLevel.Words:
                return len <= Rules.MaxWordBytes && (!UsesSegments || SoftPieces(merged, out _) == 1);
            default:
                if (!UsesSegments)
                {
                    return len <= Rules.MaxWordBytes;
                }
                int pieces = SoftPieces(merged, out int longest);
                return pieces <= Rules.MaxWords && longest <= Rules.MaxWordBytes;
        }
    }

    /// <summary>Whether the bytes lie inside one UTF-8 encoded scalar: a lead byte, then only
    /// continuation bytes, no more than the lead byte announces.</summary>
    public static bool InsideOneScalar(string repr)
    {
        if (!ByteLevel.TryByteFor(repr[0], out byte lead))
        {
            return false;
        }
        int length = lead switch
        {
            >= 0xC0 and <= 0xDF => 2,
            >= 0xE0 and <= 0xEF => 3,
            >= 0xF0 and <= 0xF7 => 4,
            _ => 1,
        };
        if (repr.Length > length)
        {
            return false;
        }
        for (int i = 1; i < repr.Length; i++)
        {
            if (!ByteLevel.TryByteFor(repr[i], out byte b) || (b & 0xC0) != 0x80)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>How many pieces of the soft split a token's text makes, and the longest in bytes.</summary>
    private int SoftPieces(string repr, out int longest)
    {
        longest = 0;
        if (_softSplit is null)
        {
            longest = repr.Length;
            return 1;
        }
        _scratch.Clear();
        _softSplit.PreTokenize(Encoding.UTF8.GetString(ByteLevel.DecodeToBytes(repr)), _scratch);
        foreach (var p in _scratch)
        {
            longest = Math.Max(longest, p.ByteLevelPiece?.Length ?? 0);
        }
        return _scratch.Count;
    }

    // ── state ────────────────────────────────────────────────────────────

    private static long Key(int a, int b) => ((long)a << 32) | (uint)b;

    private static (int A, int B) Split(long key) => ((int)(key >> 32), (int)(key & 0xFFFFFFFF));

    /// <summary>Starts over from the units as bytes; the merges list is left alone.</summary>
    private void Reset(BpeUnits units, bool segments)
    {
        _units = units;
        UsesSegments = segments;
        int count = units.Text.Length;
        long total = units.DistinctBytes;
        if (total > int.MaxValue)
        {
            throw new TokenizerException($"the distinct units hold {total:N0} bytes, more than this trainer keeps in one array; use --sample-bytes");
        }
        _tok = new int[total];
        _start = new int[count];
        _len = new int[count];
        _stamp = new int[count];
        _stampValue = 0;
        int at = 0;
        for (int u = 0; u < count; u++)
        {
            string text = units.Text[u];
            _start[u] = at;
            _len[u] = text.Length;
            foreach (char ch in text)
            {
                ByteLevel.TryByteFor(ch, out byte b);
                _tok[at++] = _layout.ByteId(b);
            }
        }
        _pairs = new Dictionary<long, long>();
        _where = new Dictionary<long, List<int>>();
        for (int u = 0; u < count; u++)
        {
            int s = _start[u];
            long w = units.Count[u];
            for (int i = 0; i + 1 < _len[u]; i++)
            {
                long key = Key(_tok[s + i], _tok[s + i + 1]);
                ref long c = ref CollectionsMarshal.GetValueRefOrAddDefault(_pairs, key, out _);
                c += w;
                AddWhere(key, u);
            }
        }
        _tokCount.Clear();
        for (int id = 0; id < _repr.Count; id++)
        {
            _tokCount.Add(0);
        }
        _unitTokens = 0;
        _coveredBytes = 0;
        for (int u = 0; u < count; u++)
        {
            int s = _start[u];
            for (int i = 0; i < _len[u]; i++)
            {
                _tokCount[_tok[s + i]] += units.Count[u];
            }
            _unitTokens += _len[u] * units.Count[u];
            if (_len[u] == 1)
            {
                _coveredBytes += units.Count[u];
            }
        }
        _sumNLogN = 0;
        for (int id = 0; id < _tokCount.Count; id++)
        {
            _sumNLogN += NLogN(_tokCount[id]);
        }
        RebuildQueue();
    }

    private void RebuildQueue()
    {
        _queue = new PriorityQueue<long, (long, long)>(_pairs.Count);
        _blocked = [];
        if (_silent)
        {
            return;
        }
        foreach (var (key, c) in _pairs)
        {
            if (c > 0)
            {
                _queue.Enqueue(key, (-c, key));
            }
        }
    }

    private void AddWhere(long key, int unit)
    {
        ref var list = ref CollectionsMarshal.GetValueRefOrAddDefault(_where, key, out bool exists);
        if (!exists || list is null)
        {
            list = [unit];
            return;
        }
        if (list[^1] != unit)
        {
            list.Add(unit);
        }
    }

    private static double NLogN(long n) => n > 1 ? n * Math.Log(n) : 0;

    // ── training ─────────────────────────────────────────────────────────

    /// <summary>Makes the next merge the rules allow; null when none has at least
    /// <c>min_count</c> occurrences.</summary>
    public BpeMerge? Step()
    {
        while (_queue.TryDequeue(out long key, out var priority))
        {
            long stored = -priority.NegCount;
            if (!_pairs.TryGetValue(key, out long current) || current <= 0)
            {
                continue;
            }
            if (current != stored)
            {
                // Stale: a lower count is queued again; a higher one already has its own entry.
                if (current < stored)
                {
                    _queue.Enqueue(key, (-current, key));
                }
                continue;
            }
            if (current < Rules.MinCount)
            {
                _queue.Enqueue(key, priority);
                return null;
            }
            var (a, b) = Split(key);
            string merged = _repr[a] + _repr[b];
            if (_idOf.ContainsKey(merged))
            {
                // The bytes are a token already, made another way: never a second id for them.
                continue;
            }
            if (!Allowed(merged))
            {
                _blocked.Add(key);
                continue;
            }
            return Merge(a, b);
        }
        return null;
    }

    /// <summary>Joins a pair wherever it occurs and records the merge.</summary>
    private BpeMerge Merge(int a, int b)
    {
        long key = Key(a, b);
        long count = _pairs.GetValueOrDefault(key);
        int c = _repr.Count;
        string merged = _repr[a] + _repr[b];
        _repr.Add(merged);
        _idOf[merged] = c;
        _tokCount.Add(0);

        _delta.Clear();
        long applied = 0;
        if (_where.TryGetValue(key, out var units))
        {
            _stampValue++;
            foreach (int u in units)
            {
                if (_stamp[u] == _stampValue)
                {
                    continue;
                }
                _stamp[u] = _stampValue;
                applied += MergeInUnit(u, a, b, c);
            }
        }
        foreach (var (k, d) in _delta)
        {
            if (d == 0)
            {
                continue;
            }
            ref long cur = ref CollectionsMarshal.GetValueRefOrAddDefault(_pairs, k, out _);
            cur += d;
            long now = cur;
            if (now <= 0)
            {
                _pairs.Remove(k);
                continue;
            }
            if (d > 0 && !_silent)
            {
                _queue.Enqueue(k, (-now, k));
            }
        }
        _pairs.Remove(key);
        _where.Remove(key);

        // Token counts, entropy and coverage.
        int[] ids = a == b ? [a, c] : [a, b, c];
        foreach (int id in ids)
        {
            _sumNLogN -= NLogN(_tokCount[id]);
        }
        _tokCount[a] -= applied;
        _tokCount[b] -= applied;
        _tokCount[c] += applied;
        foreach (int id in ids)
        {
            _sumNLogN += NLogN(_tokCount[id]);
        }
        _unitTokens -= applied;
        var record = new BpeMerge(a, b, count, applied, Tokens);
        _merges.Add(record);
        return record;
    }

    private void AddDelta(long key, long d)
    {
        ref long v = ref CollectionsMarshal.GetValueRefOrAddDefault(_delta, key, out _);
        v += d;
    }

    /// <summary>Joins (a, b) into c inside one unit, left to right, and records how the pair counts
    /// change: the pairs that touched a joined occurrence go, the pairs that touch the new token come.</summary>
    private long MergeInUnit(int u, int a, int b, int c)
    {
        int s = _start[u], n = _len[u];
        long w = _units.Count[u];
        int[] t = _tok;
        int r = 0, o = 0;
        long applied = 0;
        bool chained = false;
        while (r < n)
        {
            if (r + 1 < n && t[s + r] == a && t[s + r + 1] == b)
            {
                if (o > 0)
                {
                    int left = t[s + o - 1];
                    if (!chained)
                    {
                        AddDelta(Key(left, a), -w);
                    }
                    long lk = Key(left, c);
                    AddDelta(lk, w);
                    AddWhere(lk, u);
                }
                AddDelta(Key(a, b), -w);
                if (r + 2 < n)
                {
                    int right = t[s + r + 2];
                    AddDelta(Key(b, right), -w);
                    bool nextJoins = right == a && r + 3 < n && t[s + r + 3] == b;
                    if (!nextJoins)
                    {
                        long rk = Key(c, right);
                        AddDelta(rk, w);
                        AddWhere(rk, u);
                    }
                }
                t[s + o] = c;
                o++;
                r += 2;
                applied += w;
                chained = true;
            }
            else
            {
                t[s + o] = t[s + r];
                o++;
                r++;
                chained = false;
            }
        }
        if (o == 1 && n > 1)
        {
            _coveredBytes += w * _units.Text[u].Length;
        }
        _len[u] = o;
        return applied;
    }

    // ── changes ──────────────────────────────────────────────────────────

    /// <summary>Makes the merges that build <paramref name="text"/>, left to right, whatever their
    /// counts and the rules. Returns null when it is a token now, or the reason it cannot be.</summary>
    public string? Pin(string text, bool nfc = true)
    {
        string normalized = nfc ? text.Normalize(NormalizationForm.FormC) : text;
        if (normalized.Length == 0)
        {
            return "empty text";
        }
        string target = ByteLevel.EncodeWord(normalized);
        if (_banned.Contains(target))
        {
            return "it is banned";
        }
        if (_idOf.TryGetValue(target, out int existing))
        {
            return existing < _layout.FirstByteId ? "it is an added token" : null;
        }
        // The encoder applies merges inside one piece of the split: a token across pieces is never reached.
        var split = UsesSegments ? PhraseSplit : _softSplit;
        if (split is not null)
        {
            _scratch.Clear();
            split.PreTokenize(normalized, _scratch);
            if (_scratch.Count > 1)
            {
                return UsesSegments
                    ? "it crosses a hard splitter or an added token, which no token does"
                    : $"it spans {_scratch.Count} pieces of the split; only the phrases level makes such tokens";
            }
        }
        var seq = Encode(target);
        while (seq.Count > 1)
        {
            string merged = _repr[seq[0]] + _repr[seq[1]];
            if (_idOf.ContainsKey(merged))
            {
                return $"'{merged}' is a token already, made from other parts, so '{text}' cannot be built left to right";
            }
            Merge(seq[0], seq[1]);
            seq[0] = BaseVocab + _merges.Count - 1;
            seq.RemoveAt(1);
        }
        return null;
    }

    /// <summary>Bans a token text: removes it if it exists, with every merge built on it, and never
    /// makes it again. Returns how many merges were removed, or the reason it cannot be banned.</summary>
    public (int Removed, string? Refused) Ban(string text, bool nfc = true)
    {
        string normalized = nfc ? text.Normalize(NormalizationForm.FormC) : text;
        string target = ByteLevel.EncodeWord(normalized);
        if (target.Length <= 1)
        {
            return (0, "a single byte is always a token");
        }
        if (_idOf.TryGetValue(target, out int id) && id < _layout.FirstByteId)
        {
            return (0, "it is an added token");
        }
        _banned.Add(target);
        if (!_idOf.TryGetValue(target, out id))
        {
            return (0, null);
        }
        var gone = new HashSet<int> { id };
        var keep = new List<(string, string)>();
        int removedBeforeSegments = 0;
        for (int m = 0; m < _merges.Count; m++)
        {
            int made = BaseVocab + m;
            if (gone.Contains(made) || gone.Contains(_merges[m].Left) || gone.Contains(_merges[m].Right))
            {
                gone.Add(made);
                if (SegmentsFrom is { } sf && m < sf)
                {
                    removedBeforeSegments++;
                }
                continue;
            }
            keep.Add((_repr[_merges[m].Left], _repr[_merges[m].Right]));
        }
        int removed = _merges.Count - keep.Count;
        int? segmentsFrom = SegmentsFrom is { } from ? from - removedBeforeSegments : null;
        Replay(keep, segmentsFrom, _segmentUnits);
        return (removed, null);
    }

    /// <summary>Bans texts without changing anything else (for a resumed run's saved bans).</summary>
    public void AddBans(IEnumerable<string> byteLevelTexts)
    {
        foreach (var t in byteLevelTexts)
        {
            _banned.Add(t);
        }
    }

    /// <summary>Cuts the merges back to a size. Exact: merges are ordered.</summary>
    public void Truncate(int vocab)
    {
        int keep = Math.Max(0, vocab - BaseVocab);
        if (keep >= _merges.Count)
        {
            return;
        }
        bool segments = SegmentsFrom is { } from && keep > from;
        int? segmentsFrom = segments ? SegmentsFrom : null;
        RebuildSilently(segments ? _segmentUnits! : _pieces, segments, _merges.Take(keep).ToList());
        SegmentsFrom = segmentsFrom;
    }

    /// <summary>From here on the units are the runs between hard splitters (the phrases level): the
    /// merges so far are applied to them as the encoder would. The token count changes with the split.</summary>
    public void UseSegments(BpeUnits segments)
    {
        if (UsesSegments)
        {
            return;
        }
        _segmentUnits = segments;
        RebuildSilently(segments, true, _merges.ToList());
        SegmentsFrom = _merges.Count;
    }

    /// <summary>Starts over on these units and applies the merges without recounting them; the
    /// records given are kept as the history.</summary>
    private void RebuildSilently(BpeUnits units, bool segments, List<BpeMerge> records)
    {
        var reprs = records.Select(m => (_repr[m.Left], _repr[m.Right])).ToList();
        RemoveTokensFrom(BaseVocab);
        _merges.Clear();
        bool was = _silent;
        _silent = true;
        try
        {
            Reset(units, segments);
            foreach (var (l, r) in reprs)
            {
                if (!_idOf.TryGetValue(l, out int a) || !_idOf.TryGetValue(r, out int b))
                {
                    throw new TokenizerException($"merge '{l} {r}' joins a token that does not exist at that point");
                }
                Merge(a, b);
            }
        }
        finally
        {
            _silent = was;
        }
        _merges.Clear();
        _merges.AddRange(records);
        RebuildQueue();
    }

    /// <summary>Whether segment units are known (a truncation back past the switch keeps them).</summary>
    public bool HasSegmentUnits => _segmentUnits is not null;

    /// <summary>
    /// Starts over and makes these merges in order, recording each as it is made (count, joins,
    /// tokens): the first <paramref name="segmentsFrom"/> on the pieces, the rest on the segments.
    /// Used to continue from an existing tokenizer's merges and after a ban.
    /// </summary>
    public void Replay(IReadOnlyList<(string Left, string Right)> merges, int? segmentsFrom, BpeUnits? segments)
    {
        _segmentUnits = segments ?? _segmentUnits;
        if (segmentsFrom is { } sf && sf <= merges.Count && _segmentUnits is null)
        {
            throw new TokenizerException("these merges continue at the phrases level: the segments of the corpus are needed");
        }
        RemoveTokensFrom(BaseVocab);
        _merges.Clear();
        SegmentsFrom = null;
        bool was = _silent;
        _silent = true;
        try
        {
            Reset(_pieces, segments: false);
            for (int i = 0; i < merges.Count; i++)
            {
                if (segmentsFrom == i)
                {
                    UseSegments(_segmentUnits!);
                }
                var (l, r) = merges[i];
                if (!_idOf.TryGetValue(l, out int a) || !_idOf.TryGetValue(r, out int b))
                {
                    throw new TokenizerException($"merge {i} '{l} {r}' joins a token that does not exist at that point");
                }
                if (_idOf.ContainsKey(l + r))
                {
                    throw new TokenizerException($"merge {i} '{l} {r}' makes a token that already exists");
                }
                Merge(a, b);
            }
            if (segmentsFrom == merges.Count)
            {
                UseSegments(_segmentUnits!);
            }
        }
        finally
        {
            _silent = was;
        }
        RebuildQueue();
    }

    /// <summary>Restores saved merges (with their recorded counts) without recounting them: the state
    /// is rebuilt by applying them silently, on the segments when <paramref name="segmentsFrom"/> is set.</summary>
    public void Restore(IReadOnlyList<BpeMerge> merges, int? segmentsFrom, BpeUnits? segments)
    {
        _segmentUnits = segments ?? _segmentUnits;
        bool useSegments = segmentsFrom is not null;
        if (useSegments && _segmentUnits is null)
        {
            throw new TokenizerException("the saved merges continue at the phrases level: the segments of the corpus are needed");
        }
        foreach (var m in merges)
        {
            if (m.Left < 0 || m.Right < 0 || m.Left >= BaseVocab + merges.Count || m.Right >= BaseVocab + merges.Count)
            {
                throw new TokenizerException("the saved merges do not fit this layout");
            }
        }
        // The records name ids; give them their tokens in order, then rebuild.
        RemoveTokensFrom(BaseVocab);
        _merges.Clear();
        foreach (var m in merges)
        {
            string merged = _repr[m.Left] + _repr[m.Right];
            _idOf[merged] = _repr.Count;
            _repr.Add(merged);
            _merges.Add(m);
        }
        RebuildSilently(useSegments ? _segmentUnits! : _pieces, useSegments, merges.ToList());
        UsesSegments = useSegments;
        SegmentsFrom = segmentsFrom;
    }

    private void RemoveTokensFrom(int id)
    {
        for (int i = id; i < _repr.Count; i++)
        {
            _idOf.Remove(_repr[i]);
        }
        _repr.RemoveRange(id, _repr.Count - id);
    }

    // ── encoding with the merges so far ──────────────────────────────────

    /// <summary>Encodes a byte-level string with the merges so far (lowest rank first, leftmost of
    /// equals): the ids the encoder would give for one piece.</summary>
    public List<int> Encode(string byteLevel)
    {
        var rank = new Dictionary<long, int>(_merges.Count);
        for (int i = 0; i < _merges.Count; i++)
        {
            rank[Key(_merges[i].Left, _merges[i].Right)] = i;
        }
        var seq = new List<int>(byteLevel.Length);
        foreach (char ch in byteLevel)
        {
            ByteLevel.TryByteFor(ch, out byte b);
            seq.Add(_layout.ByteId(b));
        }
        while (seq.Count > 1)
        {
            int best = int.MaxValue, at = -1;
            for (int i = 0; i + 1 < seq.Count; i++)
            {
                if (rank.TryGetValue(Key(seq[i], seq[i + 1]), out int r) && r < best)
                {
                    best = r;
                    at = i;
                }
            }
            if (at < 0)
            {
                break;
            }
            seq[at] = BaseVocab + best;
            seq.RemoveAt(at + 1);
        }
        return seq;
    }
}
