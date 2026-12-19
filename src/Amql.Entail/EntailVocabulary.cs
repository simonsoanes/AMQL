using System.Collections.Concurrent;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Entail;

/// <summary>
/// The texts of a partner's tokens, which <c>for token … matching</c> and <c>only/forbid matching</c>
/// expand over while a program compiles: a program says what shape of token it reads, and the
/// compiler finds the tokens of that shape in the model it is built for. The single printable
/// characters are always among them, so a program with no partner (<c>entail run</c>, a fresh
/// model of characters) still has those.
/// </summary>
public sealed class EntailVocabulary
{
    private readonly string[] _texts;
    private readonly ConcurrentDictionary<string, string[]> _matches = new(StringComparer.Ordinal);

    private EntailVocabulary(IEnumerable<string> texts)
    {
        var all = new HashSet<string>(texts, StringComparer.Ordinal);
        for (char c = ' '; c <= '~'; c++)
        {
            all.Add(c.ToString());
        }
        _texts = all.ToArray();
    }

    /// <summary>The single printable characters alone.</summary>
    public static EntailVocabulary Characters { get; } = new(Array.Empty<string>());

    public static EntailVocabulary Of(IEnumerable<string> texts) => new(texts);

    public int Count => _texts.Length;

    private static readonly ConcurrentDictionary<string, (DateTime Written, EntailVocabulary Vocabulary)> Read = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The texts of the tokens in a model's <c>tokenizer.json</c>, read once per file.</summary>
    public static EntailVocabulary FromTokenizer(string tokenizerDir)
    {
        string path = Path.GetFullPath(Path.Combine(tokenizerDir, "tokenizer.json"));
        var written = File.GetLastWriteTimeUtc(path);
        if (Read.TryGetValue(path, out var known) && known.Written == written)
        {
            return known.Vocabulary;
        }
        var vocabulary = new EntailVocabulary(Texts(JsonNode.Parse(File.ReadAllText(path))!.AsObject()));
        Read[path] = (written, vocabulary);
        return vocabulary;
    }

    /// <summary>The texts that a pattern matches whole, shortest first (or longest first), and
    /// in the order of their characters' codes among those of one length.</summary>
    public IReadOnlyList<string> Matching(string pattern, bool longestFirst = false)
    {
        var found = _matches.GetOrAdd(pattern, p =>
        {
            var regex = Anchored(p);
            var list = _texts.Where(t => regex.IsMatch(t)).ToArray();
            Array.Sort(list, (a, b) => a.Length != b.Length ? a.Length.CompareTo(b.Length) : string.CompareOrdinal(a, b));
            return list;
        });
        if (!longestFirst)
        {
            return found;
        }
        var longest = (string[])found.Clone();
        Array.Sort(longest, (a, b) => a.Length != b.Length ? b.Length.CompareTo(a.Length) : string.CompareOrdinal(a, b));
        return longest;
    }

    private static readonly ConcurrentDictionary<string, Regex> Patterns = new(StringComparer.Ordinal);

    /// <summary>A pattern (.NET regular expression) that must match a whole text.</summary>
    public static Regex Anchored(string pattern) => Patterns.GetOrAdd(pattern, p =>
    {
        try
        {
            return new Regex(@"\A(?:" + p + @")\z", RegexOptions.CultureInvariant);
        }
        catch (ArgumentException e)
        {
            throw new EntailException($"'{p}' is not a pattern: {e.Message}");
        }
    });

    /// <summary>Each piece of a tokenizer's model vocabulary as the text it stands for: a byte-level
    /// piece (GPT-2, Llama 3, Qwen) as its bytes read as UTF-8, a SentencePiece one with ▁ for a
    /// blank, and a byte-fallback piece (<c>&lt;0x41&gt;</c>) as its character when that is ASCII.
    /// A piece that is part of a character is no text, and is left out; so are the added tokens,
    /// which a program names one by one.</summary>
    private static IEnumerable<string> Texts(JsonObject root)
    {
        var pieces = new List<string>();
        switch (root["model"]?["vocab"])
        {
            case JsonObject map:
                pieces.AddRange(map.Select(kv => kv.Key));
                break;
            case JsonArray list:
                pieces.AddRange(list.Select(entry => entry![0]!.GetValue<string>()));
                break;
        }
        bool byteLevel = EntailWeights.IsByteLevel(root);
        var bytes = EntailWeights.ByteLevelBytes();
        var strict = new UTF8Encoding(false, throwOnInvalidBytes: true);
        foreach (var piece in pieces)
        {
            if (byteLevel)
            {
                var raw = new byte[piece.Length];
                bool ok = true;
                for (int i = 0; i < piece.Length && ok; i++)
                {
                    ok = bytes.TryGetValue(piece[i], out raw[i]);
                }
                string? text = null;
                if (ok)
                {
                    try
                    {
                        text = strict.GetString(raw);
                    }
                    catch (DecoderFallbackException)
                    {
                    }
                }
                if (text is not null)
                {
                    yield return text;
                }
            }
            else if (piece.Length == 6 && piece.StartsWith("<0x", StringComparison.Ordinal) && piece[5] == '>' &&
                     int.TryParse(piece.AsSpan(3, 2), System.Globalization.NumberStyles.HexNumber, null, out int b))
            {
                if (b < 0x80)
                {
                    yield return ((char)b).ToString();
                }
            }
            else
            {
                yield return piece.Replace('▁', ' ');
            }
        }
    }
}
