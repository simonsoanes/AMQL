using System.Text.Json;

namespace Amql.Server;

/// <summary>
/// The values a tool call's argument may take when the request says it must be one already seen
/// (<c>"seen_values"</c>, or <c>--seen-values</c>): paths made of the names in the conversation's
/// user messages and tool results, held as a trie. A small model asked to read a file sometimes
/// invents its path (<c>src/Recur-Ink.cs</c> with <c>src/RecurrenceRule.cs</c> listed); held to this
/// set it can only write names that are in view. The copy prior (<c>--copy-prior</c>) only nudges
/// towards the same values; this rules everything else out.
/// </summary>
/// <remarks>
/// <para>A word is what the copy prior calls one unbroken word: a run of text with no blank space in
/// it, cut further at characters a path does not hold in practice (quotes, brackets, braces, angle
/// brackets, <c>, ; | =</c>), and at a colon unless a slash follows it (<c>src/a.cs:12</c> gives
/// <c>src/a.cs</c>, while <c>C:\src</c> and <c>http://x</c> stay whole). Markdown's <c>*</c> is trimmed
/// from both ends and a sentence's <c>. : ! ?</c> from the end. A word has a letter or a digit and is at
/// most <see cref="MaxLength"/> characters. A user message or tool result that is JSON is read as the
/// strings it holds, unescaped, so <c>"listing": "src/\n  a.cs"</c> gives <c>src/</c> and <c>a.cs</c>.</para>
/// <para>The set holds each word's <em>names</em>, the parts between <c>/</c> and <c>\</c>, and a held
/// value is a path of them: names joined by single slashes or backslashes, which may also lead and end
/// it. A whole path seen is therefore admitted, and so is one a tree listing shows only as a directory
/// and, indented below it, a name (<c>src/</c> then <c>RecurrenceRule.cs</c>), which no whole word would
/// spell. A name never seen (<c>Recur-Ink.cs</c>) cannot be written. A value is at most
/// <see cref="MaxLength"/> characters, so a path cannot run on forever.</para>
/// <para>The set is bounded at <see cref="MaxValues"/> distinct names. Beyond that the latest are kept,
/// read from the end of the conversation back, and <see cref="Truncated"/> says so: a name only an early
/// message held can then not be written, though the set is never empty.</para>
/// <para>The trie is the names sorted, walked by position: a node is the range of names that share the
/// characters read so far, and a character narrows it by binary search. It is immutable, so a grammar's
/// state is a node, and trying a token costs nothing to undo.</para>
/// </remarks>
public sealed class SeenValues
{
    /// <summary>The most distinct names a set holds.</summary>
    public const int MaxValues = 4096;

    /// <summary>The longest word, and the longest value, in characters.</summary>
    public const int MaxLength = 400;

    private static readonly char[] Breaks = "\"'`()[]{}<>,;|=".ToCharArray();
    private static readonly char[] Separators = ['/', '\\'];

    private readonly string[] _values;

    private SeenValues(string[] values, bool truncated)
    {
        _values = values;
        Truncated = truncated;
    }

    /// <summary>How many names the set holds.</summary>
    public int Count => _values.Length;

    /// <summary>More names were seen than the set holds: the earliest were left out.</summary>
    public bool Truncated { get; }

    /// <summary>The names, sorted ordinally.</summary>
    public IReadOnlyList<string> Values => _values;

    /// <summary>A place in a value: the names <c>[Lo, Hi)</c> share the first <c>Depth</c> characters of
    /// the name being written; <c>Length</c> characters of the value are written, and <c>Named</c> says a
    /// whole name stands before the latest separator.</summary>
    public readonly record struct Node(int Lo, int Hi, int Depth, int Length, bool Named);

    /// <summary>Nothing written yet.</summary>
    public Node Root => new(0, _values.Length, 0, 0, false);

    /// <summary>The place after one more character, or null when no value goes on with it.</summary>
    public Node? Step(Node node, char c)
    {
        if (node.Length >= MaxLength)
        {
            return null;
        }
        if (c is '/' or '\\')
        {
            // A separator leads the value, or follows a whole name; never two in a row.
            return node.Length == 0 || (node.Depth > 0 && IsName(node))
                ? new Node(0, _values.Length, 0, node.Length + 1, node.Length > 0)
                : null;
        }
        // Within a node every name shares the first Depth characters, so ordinal order sorts them by the
        // character at Depth (a name that ends there first): the ones with c are one run.
        int lo = Lower(node, c), hi = c == char.MaxValue ? node.Hi : Lower(node, (char)(c + 1));
        return lo < hi ? new Node(lo, hi, node.Depth + 1, node.Length + 1, node.Named) : null;
    }

    /// <summary>Whether what is written is a whole value: it ends with a whole name, or with a separator after one.</summary>
    public bool IsValue(Node node) => node.Depth > 0 ? IsName(node) : node.Named;

    private bool IsName(Node node) => node.Lo < node.Hi && _values[node.Lo].Length == node.Depth;

    /// <summary>Whether <paramref name="value"/> is a whole value of this set.</summary>
    public bool Admits(string value)
    {
        Node? at = Root;
        foreach (char c in value)
        {
            at = Step(at.Value, c);
            if (at is null)
            {
                return false;
            }
        }
        return IsValue(at!.Value);
    }

    // The first name in the node whose character at Depth is at least c.
    private int Lower(Node node, char c)
    {
        int lo = node.Lo, hi = node.Hi;
        while (lo < hi)
        {
            int mid = (lo + hi) >>> 1;
            string v = _values[mid];
            if (v.Length > node.Depth && v[node.Depth] >= c)
            {
                hi = mid;
            }
            else
            {
                lo = mid + 1;
            }
        }
        return lo;
    }

    /// <summary>The set of the names in <paramref name="texts"/> (in conversation order; the latest are
    /// kept when there are more than <paramref name="limit"/>).</summary>
    public static SeenValues Of(IEnumerable<string?> texts, int limit = MaxValues)
    {
        var kept = new HashSet<string>(StringComparer.Ordinal);
        bool truncated = false;
        foreach (string? text in texts.Reverse())
        {
            if (string.IsNullOrEmpty(text))
            {
                continue;
            }
            var names = Strings(text).SelectMany(Words).SelectMany(Names).ToList();
            for (int i = names.Count - 1; i >= 0; i--)
            {
                if (kept.Count >= limit)
                {
                    truncated |= !kept.Contains(names[i]);
                    continue;
                }
                kept.Add(names[i]);
            }
        }
        var values = kept.ToArray();
        Array.Sort(values, StringComparer.Ordinal);
        return new SeenValues(values, truncated);
    }

    /// <summary>The words a text holds, in order (see the remarks).</summary>
    public static IEnumerable<string> Words(string text)
    {
        foreach (string word in text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            foreach (string piece in word.Split(Breaks, StringSplitOptions.RemoveEmptyEntries))
            {
                foreach (string part in AtColons(piece))
                {
                    string v = part.TrimStart('*').TrimEnd('.', ':', '!', '?', '*');
                    if (v.Length is > 0 and <= MaxLength && v.Any(char.IsLetterOrDigit))
                    {
                        yield return v;
                    }
                }
            }
        }
    }

    /// <summary>A word's names: its parts between separators (<c>.</c> and <c>..</c> among them).</summary>
    private static IEnumerable<string> Names(string word) =>
        word.Split(Separators, StringSplitOptions.RemoveEmptyEntries).Where(n => n is "." or ".." || n.Any(char.IsLetterOrDigit));

    // Cut at a colon that no slash follows: a line number, a label; not a drive or a scheme.
    private static IEnumerable<string> AtColons(string piece)
    {
        int start = 0;
        for (int i = 0; i < piece.Length; i++)
        {
            if (piece[i] == ':' && !(i + 1 < piece.Length && piece[i + 1] is '/' or '\\'))
            {
                if (i > start)
                {
                    yield return piece[start..i];
                }
                start = i + 1;
            }
        }
        if (start < piece.Length)
        {
            yield return piece[start..];
        }
    }

    /// <summary>A text as the strings it holds: a JSON document's string values, unescaped, or the text itself.</summary>
    private static IEnumerable<string> Strings(string text)
    {
        string trimmed = text.TrimStart();
        if (trimmed.Length > 0 && trimmed[0] is '{' or '[')
        {
            var found = new List<string>();
            try
            {
                using var doc = JsonDocument.Parse(text);
                Collect(doc.RootElement, found);
                return found;
            }
            catch (JsonException)
            {
            }
        }
        return [text];

        static void Collect(JsonElement e, List<string> found)
        {
            switch (e.ValueKind)
            {
                case JsonValueKind.String:
                    found.Add(e.GetString()!);
                    break;
                case JsonValueKind.Array:
                    foreach (var item in e.EnumerateArray())
                    {
                        Collect(item, found);
                    }
                    break;
                case JsonValueKind.Object:
                    foreach (var p in e.EnumerateObject())
                    {
                        Collect(p.Value, found);
                    }
                    break;
            }
        }
    }
}

/// <summary>
/// Which string arguments of which tools must be values already seen: <c>{"read_file": ["path"]}</c>.
/// Only the arguments listed are held, so a tool that creates a file stays free. Set per request with
/// <c>"seen_values"</c>, or for every request with <c>--seen-values tool:argument,…</c> (off by default).
/// </summary>
public sealed class SeenValueRule
{
    private SeenValueRule(IReadOnlyDictionary<string, IReadOnlyList<string>> arguments) => Arguments = arguments;

    /// <summary>Per tool, the arguments held to the seen values.</summary>
    public IReadOnlyDictionary<string, IReadOnlyList<string>> Arguments { get; }

    /// <summary>Whether <paramref name="argument"/> of <paramref name="tool"/> is held.</summary>
    public bool Holds(string tool, string argument) =>
        Arguments.TryGetValue(tool, out var list) && list.Contains(argument, StringComparer.Ordinal);

    /// <summary>The command line's form: <c>tool:argument[,tool:argument…]</c>.</summary>
    public static SeenValueRule Parse(string spec)
    {
        var map = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (string pair in spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int colon = pair.LastIndexOf(':');
            if (colon <= 0 || colon == pair.Length - 1)
            {
                throw new ArgumentException($"--seen-values takes tool:argument[,tool:argument…], not '{pair}'");
            }
            Add(map, pair[..colon].Trim(), pair[(colon + 1)..].Trim());
        }
        return Of(map);
    }

    /// <summary>A request's form: an object of tool names, each with a list of argument names.</summary>
    public static SeenValueRule FromJson(JsonElement field)
    {
        if (field.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentException("'seen_values' takes an object: {\"tool\": [\"argument\", …]}");
        }
        var map = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (var tool in field.EnumerateObject())
        {
            if (tool.Value.ValueKind != JsonValueKind.Array || tool.Value.EnumerateArray().Any(a => a.ValueKind != JsonValueKind.String))
            {
                throw new ArgumentException($"'seen_values.{tool.Name}' takes a list of argument names");
            }
            foreach (var argument in tool.Value.EnumerateArray())
            {
                Add(map, tool.Name, argument.GetString()!);
            }
        }
        return Of(map);
    }

    /// <summary>
    /// What a request holds: its <c>"seen_values"</c> when it gives the field (<c>{}</c> or null: nothing),
    /// else <paramref name="fallback"/>, with the names in <paramref name="texts"/> (the user messages and
    /// tool results, in order). Null when nothing is held or nothing has been seen: an empty set would
    /// leave a held argument no value at all, so it is not held.
    /// </summary>
    public static SeenArguments? For(JsonElement body, SeenValueRule? fallback, IEnumerable<string?> texts)
    {
        var rule = fallback;
        if (body.ValueKind == JsonValueKind.Object && body.TryGetProperty("seen_values", out var field))
        {
            rule = field.ValueKind == JsonValueKind.Null ? null : FromJson(field);
        }
        if (rule is null || rule.Arguments.Count == 0)
        {
            return null;
        }
        var values = SeenValues.Of(texts);
        return values.Count == 0 ? null : new SeenArguments(rule, values);
    }

    public override string ToString() =>
        string.Join(",", Arguments.SelectMany(t => t.Value.Select(a => $"{t.Key}:{a}")));

    private static void Add(Dictionary<string, List<string>> map, string tool, string argument)
    {
        if (tool.Length == 0 || argument.Length == 0)
        {
            throw new ArgumentException("a seen-values entry needs a tool and an argument name");
        }
        if (!map.TryGetValue(tool, out var list))
        {
            map[tool] = list = new List<string>();
        }
        if (!list.Contains(argument))
        {
            list.Add(argument);
        }
    }

    private static SeenValueRule Of(Dictionary<string, List<string>> map) =>
        new(map.ToDictionary(p => p.Key, p => (IReadOnlyList<string>)p.Value, StringComparer.Ordinal));
}

/// <summary>A request's held arguments and the values they may take.</summary>
public sealed record SeenArguments(SeenValueRule Rule, SeenValues Values);
