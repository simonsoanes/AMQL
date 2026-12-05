using System.Globalization;
using System.Text;

namespace Amql.Hf;

/// <summary>
/// The BERT tokenizer pipeline nomic-bert ships: BertNormalizer (clean text,
/// pad CJK, strip accents, lowercase), BertPreTokenizer (whitespace and
/// punctuation splits), and greedy longest-match WordPiece with a "##"
/// continuation prefix and an [UNK] fallback. Mirrors HF tokenizers'
/// <c>WordPiece</c> model and <c>BertNormalizer</c>/<c>BertPreTokenizer</c>.
/// </summary>
public sealed class WordPieceModel
{
    public required Dictionary<string, int> Vocab { get; init; }
    public required int UnkId { get; init; }
    public required string Prefix { get; init; }
    public required int MaxInputCharsPerWord { get; init; }
    public bool Lowercase { get; init; }
    public bool StripAccents { get; init; }
    public bool CleanText { get; init; } = true;
    public bool HandleChineseChars { get; init; } = true;

    /// <summary>BertNormalizer: control characters removed, whitespace runs
    /// collapsed, CJK ideographs padded with spaces, accents stripped and
    /// text lowercased as the file declares.</summary>
    public string Normalize(string text)
    {
        var sb = new StringBuilder(text.Length);
        bool pendingSpace = false;
        foreach (var rune in text.EnumerateRunes())
        {
            int cp = rune.Value;
            if (cp == 0 || cp == 0xFFFD)
            {
                continue;
            }
            var cat = Rune.GetUnicodeCategory(rune);
            if (CleanText && (cat == UnicodeCategory.Control || cat == UnicodeCategory.Format))
            {
                // \t \n \r are whitespace, not removable controls
                if (cp == '\t' || cp == '\n' || cp == '\r')
                {
                    pendingSpace = sb.Length > 0;
                }
                continue;
            }
            if (IsWhitespace(cp, cat))
            {
                pendingSpace = sb.Length > 0;
                continue;
            }
            if (pendingSpace)
            {
                sb.Append(' ');
                pendingSpace = false;
            }
            if (HandleChineseChars && IsChineseChar(cp))
            {
                if (sb.Length > 0)
                {
                    sb.Append(' ');
                }
                sb.Append(rune.ToString());
                sb.Append(' ');
                continue;
            }
            sb.Append(rune.ToString());
        }
        string s = sb.ToString();
        if (StripAccents)
        {
            var decomposed = s.Normalize(NormalizationForm.FormD);
            var stripped = new StringBuilder(decomposed.Length);
            foreach (var rune in decomposed.EnumerateRunes())
            {
                if (Rune.GetUnicodeCategory(rune) != UnicodeCategory.NonSpacingMark)
                {
                    stripped.Append(rune.ToString());
                }
            }
            s = stripped.ToString();
        }
        if (Lowercase)
        {
            s = s.ToLowerInvariant();
        }
        return s;
    }

    private static bool IsWhitespace(int cp, UnicodeCategory cat) =>
        cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cat == UnicodeCategory.SpaceSeparator;

    /// <summary>HF's <c>_is_chinese_char</c>: the CJK ideograph blocks (kana
    /// and hangul are not included).</summary>
    private static bool IsChineseChar(int cp) =>
        cp is >= 0x4E00 and <= 0x9FFF
        or >= 0x3400 and <= 0x4DBF
        or >= 0x20000 and <= 0x2A6DF
        or >= 0x2A700 and <= 0x2B73F
        or >= 0x2B740 and <= 0x2B81F
        or >= 0x2B820 and <= 0x2CEAF
        or >= 0xF900 and <= 0xFAFF
        or >= 0x2F800 and <= 0x2FA1F;

    /// <summary>BertPreTokenizer: whitespace separates, and every punctuation
    /// character is a piece of its own.</summary>
    public static List<string> PreTokenize(string text)
    {
        var pieces = new List<string>();
        var current = new StringBuilder();
        void Flush()
        {
            if (current.Length > 0)
            {
                pieces.Add(current.ToString());
                current.Clear();
            }
        }
        foreach (var rune in text.EnumerateRunes())
        {
            int cp = rune.Value;
            if (IsWhitespace(cp, Rune.GetUnicodeCategory(rune)))
            {
                Flush();
            }
            else if (IsPunctuation(cp))
            {
                Flush();
                pieces.Add(rune.ToString());
            }
            else
            {
                current.Append(rune.ToString());
            }
        }
        Flush();
        return pieces;
    }

    private static bool IsPunctuation(int cp)
    {
        // ASCII punctuation ranges, then every Unicode P* category.
        if (cp is >= 33 and <= 47 or >= 58 and <= 64 or >= 91 and <= 96 or >= 123 and <= 126)
        {
            return true;
        }
        var cat = Rune.GetUnicodeCategory(new Rune(cp));
        return cat is UnicodeCategory.ConnectorPunctuation or UnicodeCategory.DashPunctuation
            or UnicodeCategory.OpenPunctuation or UnicodeCategory.ClosePunctuation
            or UnicodeCategory.InitialQuotePunctuation or UnicodeCategory.FinalQuotePunctuation
            or UnicodeCategory.OtherPunctuation;
    }

    /// <summary>Greedy longest-match-first subword tokenization of one
    /// pre-tokenized word; a word with any unmatched piece becomes [UNK]
    /// whole, as does one over the character limit.</summary>
    public List<int> TokenizeWord(string word)
    {
        var ids = new List<int>();
        if (word.Length == 0)
        {
            return ids;
        }
        if (word.Length > MaxInputCharsPerWord)
        {
            ids.Add(UnkId);
            return ids;
        }
        int start = 0;
        while (start < word.Length)
        {
            int end = word.Length;
            int found = -1;
            while (start < end)
            {
                string piece = word[start..end];
                if (start > 0)
                {
                    piece = Prefix + piece;
                }
                if (Vocab.TryGetValue(piece, out int id))
                {
                    found = id;
                    break;
                }
                end--;
            }
            if (found < 0)
            {
                ids.Clear();
                ids.Add(UnkId);
                return ids;
            }
            ids.Add(found);
            start = end;
        }
        return ids;
    }

    /// <summary>The WordPiece decoder: tokens joined with spaces, "##"
    /// continuations fused, and (with cleanup) spaces before punctuation and
    /// contraction suffixes removed.</summary>
    public string Decode(IReadOnlyList<string> tokens, bool cleanup)
    {
        string s = string.Join(" ", tokens);
        if (Prefix.Length > 0)
        {
            s = s.Replace(" " + Prefix, "");
        }
        if (cleanup)
        {
            foreach (var (from, to) in new[]
            {
                (" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","),
                (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"),
                (" 've", "'ve"), (" 're", "'re"), (" 'll", "'ll"), (" 'd", "'d"),
            })
            {
                s = s.Replace(from, to);
            }
        }
        return s.Trim();
    }
}
