using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Hf;

namespace Amql.Entail;

/// <summary>
/// A grounding guard: while the partner writes a record in a format the conversation uses, the
/// record's continuations are steered toward records the conversation actually contains.
/// <para>
/// The folder holds <c>grounding.json</c>: tables (<c>name</c>, <c>pattern</c>) and lanes
/// (<c>table</c>; <c>mode</c> <c>prefer</c> or <c>only</c>; <c>margin</c> for prefer; <c>open</c>, a
/// pattern that must match the end of the text written so far, whose start is the record's first
/// character). At prefill, every pattern's matches over the rendered conversation become a trie
/// of the partner's own token ids for them. At each step, a lane whose pattern matches the end of
/// the text opens a span from that token; the span is walked down the trie, and the next token is
/// steered toward the node's children: <c>prefer</c> tilts a near tie toward them
/// (<see cref="EntailVerdict.PreferNear"/>), <c>only</c> permits them and the closing tokens alone.
/// A span that leaves every record is left alone and recorded in <see cref="Ungrounded"/>.
/// </para>
/// <para>Nothing acts inside the thinking block: the guard wakes when the prompt already shows
/// the block closed (thinking off) or when the partner writes the closing text itself.</para>
/// </summary>
public sealed class EntailGroundingAdapter : IEntailAdapter
{
    public const string ConfigFile = "grounding.json";

    private sealed record Table(string Name, Regex Pattern, Regex Key);
    private sealed record LaneSpec(string Key, Table Table, bool Only, float Margin, Regex Open);

    private sealed class Node
    {
        public readonly Dictionary<int, Node> Children = new();
        public bool End;
    }

    private readonly HfTokenizer _tokenizer;
    private readonly List<Table> _tables;
    private readonly List<LaneSpec> _lanes;
    private readonly string[] _thinkCloses;
    private readonly int[] _closers;

    private readonly Dictionary<string, Node> _tries = new(StringComparer.Ordinal);
    private readonly List<int> _ids = new();
    private readonly List<int> _starts = new();
    private readonly StringBuilder _text = new();
    private readonly Dictionary<string, int> _spanFrom = new(StringComparer.Ordinal);
    private readonly List<(string Lane, string Span)> _ungrounded = new();
    private bool _pastThinking;

    public EntailAdapterManifest Manifest { get; }

    /// <summary>Spans a lane saw leave every record of its table, with the lane's key.</summary>
    public IReadOnlyList<(string Lane, string Span)> Ungrounded => _ungrounded;

    private EntailGroundingAdapter(EntailAdapterManifest manifest, HfTokenizer tokenizer, List<Table> tables, List<LaneSpec> lanes, string[] thinkCloses, int[] closers)
    {
        Manifest = manifest;
        _tokenizer = tokenizer;
        _tables = tables;
        _lanes = lanes;
        _thinkCloses = thinkCloses;
        _closers = closers;
    }

    public static EntailGroundingAdapter Open(string dir, string partnerTokenizerDir)
    {
        string path = Path.Combine(dir, ConfigFile);
        if (!File.Exists(path))
        {
            throw new EntailException($"{dir}: no {ConfigFile}");
        }
        var json = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
        string program = json["program"]?.GetValue<string>() ?? $"grounding/{Path.GetFileName(dir.TrimEnd('/', '\\'))}";
        var tokenizer = HfTokenizer.FromModelDir(partnerTokenizerDir);
        var tables = new List<Table>();
        foreach (var t in json["tables"]!.AsArray())
        {
            var o = t!.AsObject();
            // The pattern finds a record in the conversation; the key (the pattern itself when
            // absent) is the part that identifies it, and the part a restatement must reproduce.
            string pattern = o["pattern"]!.GetValue<string>();
            string key = o["key"]?.GetValue<string>() ?? pattern;
            tables.Add(new Table(o["name"]!.GetValue<string>(), Compiled(path, pattern), Compiled(path, key)));
        }
        var lanes = new List<LaneSpec>();
        foreach (var l in json["lanes"]!.AsArray())
        {
            var o = l!.AsObject();
            string tableName = o["table"]!.GetValue<string>();
            Table table = tables.FirstOrDefault(t => t.Name == tableName) ?? throw new EntailException($"{path}: a lane names no table '{tableName}'");
            string mode = o["mode"]?.GetValue<string>() ?? "prefer";
            if (mode is not ("prefer" or "only"))
            {
                throw new EntailException($"{path}: a lane's mode '{mode}' is neither prefer nor only");
            }
            string open = o["open"]!.GetValue<string>();
            float margin = (float)(o["margin"]?.GetValue<double>() ?? 2.0);
            if (margin <= 0)
            {
                throw new EntailException($"{path}: a prefer lane's margin is a number above 0");
            }
            lanes.Add(new LaneSpec($"{program}/{tableName}/{lanes.Count}", table, mode == "only", margin, Compiled(path, open.EndsWith('$') ? open : open + "$")));
        }
        string thinkClose = json["think_close"]?.GetValue<string>() ?? "";
        // The marks a template may close a thinking block with, when the config names none: the
        // guard wakes when it sees one of them, in the prompt (thinking off) or from the partner.
        string[] closes = thinkClose.Length > 0 ? [thinkClose] : ["```", "</think>", "<|end_thinking|>", "<|end_of_thinking|>"];
        var closers = new List<int>();
        if (tokenizer.AddedTokenId("<|im_end|>") is { } end)
        {
            closers.Add(end);
        }
        foreach (string text in new[] { "\n", "\n\n" })
        {
            closers.AddRange(tokenizer.EncodeToIds(text));
        }
        return new EntailGroundingAdapter(new EntailAdapterManifest(program, EntailAdapterManifest.TokenizerHash(partnerTokenizerDir), new Dictionary<int, int>(), []),
            tokenizer, tables, lanes, closes, closers.Distinct().ToArray());
    }

    private static Regex Compiled(string path, string pattern)
    {
        try
        {
            return new Regex(pattern, RegexOptions.Compiled);
        }
        catch (ArgumentException e)
        {
            throw new EntailException($"{path}: the pattern '{pattern}' does not compile: {e.Message}");
        }
    }

    public IEntailAdapter Sibling() => new EntailGroundingAdapter(Manifest, _tokenizer, _tables, _lanes, _thinkCloses, _closers);

    public void Reset()
    {
        _ids.Clear();
        _starts.Clear();
        _text.Clear();
        _spanFrom.Clear();
        _ungrounded.Clear();
        _pastThinking = false;
    }

    public EntailVerdict Prefill(int[] partnerTokens)
    {
        Reset();
        var text = new StringBuilder(partnerTokens.Length * 4);
        foreach (int id in partnerTokens)
        {
            text.Append(_tokenizer.DecodeText([id], false));
        }
        foreach (var table in _tables)
        {
            var root = new Node();
            foreach (Match m in table.Pattern.Matches(text.ToString()))
            {
                // The record's key as the partner writes it: after a space (the common case, so the
                // first token carries the space) and at a line's start. The prompt's own tokens
                // are not used: there a key's first letter is often merged into the punctuation
                // before it (": A", "; C"), which the partner never reproduces.
                var key = table.Key.Match(m.Value);
                string written = key.Success ? key.Value : m.Value;
                Add(root, _tokenizer.EncodeToIds(" " + written));
                Add(root, _tokenizer.EncodeToIds(written));
            }
            _tries[table.Name] = root;
        }
        // Inside the thinking block until the block's close has been written: in the prompt
        // (thinking off) or by the partner (thinking on). A text with no assistant turn at all
        // has no block to wait for.
        string all = text.ToString();
        int opener = all.LastIndexOf("<|im_start|>assistant", StringComparison.Ordinal);
        _pastThinking = opener < 0 || _thinkCloses.Any(c => all.IndexOf(c, opener, StringComparison.Ordinal) >= 0);
        return EntailVerdict.Silence;
    }

    private static void Add(Node root, IEnumerable<int> ids)
    {
        var node = root;
        foreach (int id in ids)
        {
            node = node.Children.TryGetValue(id, out var child) ? child : node.Children[id] = new Node();
        }
        node.End = true;
    }

    /// <summary>The token whose text holds the character at <paramref name="charIndex"/>.</summary>
    private static int TokenAt(List<int> starts, int charIndex)
    {
        int lo = 0, hi = starts.Count - 1;
        while (lo < hi)
        {
            int mid = (lo + hi + 1) / 2;
            if (starts[mid] <= charIndex)
            {
                lo = mid;
            }
            else
            {
                hi = mid - 1;
            }
        }
        return lo;
    }

    public EntailVerdict Step(int partnerToken)
    {
        _starts.Add(_text.Length);
        _ids.Add(partnerToken);
        string piece = _tokenizer.DecodeText([partnerToken], false);
        _text.Append(piece);
        if (!_pastThinking)
        {
            string written = _text.ToString();
            if (_thinkCloses.Any(c => written.Contains(c, StringComparison.Ordinal)))
            {
                _pastThinking = true;
            }
            return EntailVerdict.Silence;
        }
        // A lane's pattern is anchored at the end of the text, and a record never spans lines, so
        // only the current line is matched: the step costs the line's length, not the text's.
        string text = _text.ToString();
        int offset = text.LastIndexOf('\n') + 1;
        string line = offset == 0 ? text : text[offset..];
        EntailVerdict? verdict = null;
        foreach (var lane in _lanes)
        {
            var open = lane.Open.Match(line);
            if (open.Success)
            {
                _spanFrom[lane.Key] = TokenAt(_starts, open.Index + offset);
            }
            if (!_spanFrom.TryGetValue(lane.Key, out int from))
            {
                continue;
            }
            var node = _tries[lane.Table.Name];
            bool prefix = true;
            for (int i = from; i < _ids.Count && prefix; i++)
            {
                prefix = node.Children.TryGetValue(_ids[i], out node!);
            }
            if (!prefix)
            {
                // The span left every record of the table: nothing more is said of it, and it is kept.
                _spanFrom.Remove(lane.Key);
                _ungrounded.Add((lane.Key, Span(from)));
                continue;
            }
            if (node.Children.Count == 0)
            {
                // A whole record; what follows is not part of it.
                _spanFrom.Remove(lane.Key);
                continue;
            }
            verdict ??= new EntailVerdict();
            if (lane.Only)
            {
                verdict.Allow(node.Children.Keys.Concat(_closers));
            }
            else
            {
                verdict.PreferNear(node.Children.Keys, lane.Margin);
            }
        }
        return verdict ?? EntailVerdict.Silence;
    }

    private string Span(int from)
    {
        var sb = new StringBuilder();
        for (int i = from; i < _ids.Count; i++)
        {
            sb.Append(_tokenizer.DecodeText([_ids[i]], false));
        }
        return sb.ToString();
    }

    public void Dispose() { }
}
