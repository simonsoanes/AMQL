namespace Amql.Inference;

/// <summary>
/// Drafts copied from the context: a reply that repeats text it has already seen (a code edit,
/// a tool call's arguments, a quoted passage) is likely to go on as the earlier occurrence did.
/// The index keeps the sequence's tokens (prompt and reply) and, for every position, the hash of
/// the <see cref="KeyLength"/> tokens ending there, chained to the previous position with the
/// same key. Extending it is O(<see cref="KeyLength"/>) a token; finding the earlier occurrences
/// of the latest tokens walks the chain from the most recent one; taking tokens back
/// (<see cref="Truncate"/>) pops the chains, so the index is always exactly the index of its tokens.
/// <para>
/// A suffix automaton finds the longest earlier match in amortised O(1) too, but cannot take
/// tokens back; the chained hash can, and a match of at least the key length is what the drafts
/// need (shorter matches fire on prose's common phrases, whose drafts rarely hold).
/// </para>
/// </summary>
public sealed class CopyDraftIndex
{
    /// <summary>The longest match measured when choosing among occurrences.</summary>
    public const int LongestMatch = 32;

    /// <summary>Earlier occurrences looked at for one draft, most recent first.</summary>
    public const int Candidates = 16;

    private readonly List<int> _tokens = new();
    private readonly List<int> _prev = new();        // per position: the previous position with its key, or -1
    private readonly List<ulong> _keys = new();      // per position: its key's hash (0: none, too early or an image)
    private readonly Dictionary<ulong, int> _head = new();

    /// <summary>Tokens a match must cover at least: the key's length.</summary>
    public int KeyLength { get; }

    public CopyDraftIndex(int keyLength)
    {
        if (keyLength < 1 || keyLength > LongestMatch)
        {
            throw new ArgumentOutOfRangeException(nameof(keyLength), $"a key is 1 to {LongestMatch} tokens");
        }
        KeyLength = keyLength;
    }

    public CopyDraftIndex(int keyLength, IEnumerable<int> tokens) : this(keyLength)
    {
        foreach (int t in tokens)
        {
            Add(t);
        }
    }

    public int Count => _tokens.Count;

    public int this[int i] => _tokens[i];

    public IReadOnlyList<int> Tokens => _tokens;

    /// <summary>Appends a token (negative ids, an image's, are kept but never matched or drafted).</summary>
    public void Add(int token)
    {
        _tokens.Add(token);
        int p = _tokens.Count - 1;
        ulong key = Key(p);
        _keys.Add(key);
        if (key == 0)
        {
            _prev.Add(-1);
            return;
        }
        _prev.Add(_head.TryGetValue(key, out int before) ? before : -1);
        _head[key] = p;
    }

    public void AddRange(IEnumerable<int> tokens)
    {
        foreach (int t in tokens)
        {
            Add(t);
        }
    }

    /// <summary>Takes tokens back until <paramref name="count"/> remain.</summary>
    public void Truncate(int count)
    {
        if (count < 0 || count > _tokens.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }
        for (int p = _tokens.Count - 1; p >= count; p--)
        {
            ulong key = _keys[p];
            if (key != 0)
            {
                if (_prev[p] >= 0)
                {
                    _head[key] = _prev[p];
                }
                else
                {
                    _head.Remove(key);
                }
            }
            _tokens.RemoveAt(p);
            _keys.RemoveAt(p);
            _prev.RemoveAt(p);
        }
    }

    // The hash of the key tokens ending at p, or 0 when there are not enough of them or one is an image's.
    private ulong Key(int p)
    {
        if (p + 1 < KeyLength)
        {
            return 0;
        }
        ulong h = 0xcbf29ce484222325UL;
        for (int i = p - KeyLength + 1; i <= p; i++)
        {
            int t = _tokens[i];
            if (t < 0)
            {
                return 0;
            }
            h = (h ^ (uint)t) * 0x100000001b3UL;
            h ^= h >> 29;
        }
        return h == 0 ? 1 : h;
    }

    /// <summary>One earlier occurrence of the latest tokens: where it ends, how many tokens it
    /// matches (at least the key length, at most <see cref="LongestMatch"/>), and what followed it.</summary>
    public readonly record struct Match(int End, int Length, int[] Continuation);

    /// <summary>
    /// The earlier occurrences of the latest tokens, best first: the longest match, the most
    /// recent among equally long ones, each with up to <paramref name="max"/> tokens that
    /// followed it (stopping at an image). Up to <paramref name="branches"/> of them, each
    /// continuing differently from those before it (their first tokens differ). Empty when the
    /// latest <see cref="KeyLength"/> tokens did not occur before.
    /// </summary>
    public IReadOnlyList<Match> Find(int max, int branches = 1)
    {
        int n = _tokens.Count;
        if (max < 1 || branches < 1 || n < KeyLength + 1 || _keys[n - 1] == 0)
        {
            return Array.Empty<Match>();
        }
        var found = new List<Match>(branches);
        int looked = 0;
        for (int p = _prev[n - 1]; p >= 0 && looked < Candidates; p = _prev[p])
        {
            looked++;
            int length = 0;
            while (length < LongestMatch && p - length >= 0 && _tokens[p - length] == _tokens[n - 1 - length])
            {
                length++;
            }
            if (length < KeyLength)
            {
                continue;   // a hash collision
            }
            int count = 0;
            while (count < max && p + 1 + count < n && _tokens[p + 1 + count] >= 0)
            {
                count++;
            }
            if (count == 0)
            {
                continue;
            }
            var match = new Match(p, length, _tokens.GetRange(p + 1, count).ToArray());
            // Keep the best few, each with its own first token; a later (older) occurrence
            // displaces one only by matching longer.
            int same = found.FindIndex(m => m.Continuation[0] == match.Continuation[0]);
            if (same >= 0)
            {
                if (match.Length > found[same].Length)
                {
                    found[same] = match;
                }
            }
            else if (found.Count < branches)
            {
                found.Add(match);
            }
            else
            {
                int worst = 0;
                for (int i = 1; i < found.Count; i++)
                {
                    if (found[i].Length <= found[worst].Length)
                    {
                        worst = i;
                    }
                }
                if (match.Length > found[worst].Length)
                {
                    found[worst] = match;
                }
            }
            if (branches == 1 && found[0].Length == LongestMatch)
            {
                break;
            }
        }
        // Longest first; among equals the more recent (larger End).
        found.Sort((a, b) => a.Length != b.Length ? b.Length.CompareTo(a.Length) : b.End.CompareTo(a.End));
        return found;
    }

    /// <summary>The best draft (<see cref="Find"/>'s first), or null.</summary>
    public int[]? Draft(int max) => Find(max) is { Count: > 0 } found ? found[0].Continuation : null;
}

/// <summary>
/// How many tokens a copy draft asks for: it grows while drafts are kept whole (the reply is
/// copying) and shrinks to just past what was kept when one is cut short (the copy diverged).
/// </summary>
public sealed class CopyPace(int most)
{
    public int Most { get; } = Math.Max(1, most);

    public int Next { get; private set; } = Math.Min(4, Math.Max(1, most));

    public void Saw(int drafted, int kept)
    {
        if (drafted <= 0)
        {
            return;
        }
        Next = kept >= drafted
            ? Math.Min(Most, Math.Max(Next, drafted) + 2)
            : Math.Max(1, Math.Min(Next, kept + 1));
    }
}
