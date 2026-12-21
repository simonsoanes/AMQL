using System.Numerics;
using System.Text;

namespace Amql.Classify;

/// <summary>
/// What deduplication compares of a row, and the sketches made of it: the compared text (the chosen columns, or the
/// template, or every column, each normalised, joined by U+001F so <c>("ab","c")</c> is not <c>("a","bc")</c>), its
/// 128-bit hash, its shingles and their MinHash. Not thread-safe (it keeps buffers); one per reader.
/// </summary>
public sealed class DedupeText
{
    /// <summary>MinHash values kept for each row (the signature has one byte of each).</summary>
    public const int Permutations = 128;

    /// <summary>Bands of the index: a near-duplicate shares at least one whole band with the earlier row.</summary>
    public const int Bands = 8;

    /// <summary>Between the compared text of two columns.</summary>
    public const char Separator = '\u001F';

    private readonly DedupeSpec _spec;
    private readonly Template? _template;
    private readonly string[] _fields;
    private readonly ulong[] _a = new ulong[Permutations];
    private readonly ulong[] _b = new ulong[Permutations];
    private readonly ulong[] _bandSeeds = new ulong[Bands];
    private readonly List<ulong> _tokens = new();
    private readonly StringBuilder _builder = new();

    public DedupeText(DedupeSpec spec)
    {
        _spec = spec;
        _template = spec.Template is { } t ? Template.Parse(t) : null;
        _fields = spec.Fields.Select(RuleEngine.ColumnName).ToArray();
        ulong state = 0x5DEECE66DUL;   // fixed: the same rows give the same sketches in every run
        for (int i = 0; i < Permutations; i++)
        {
            _a[i] = DedupeHash.SplitMix(ref state) | 1;
            _b[i] = DedupeHash.SplitMix(ref state);
        }
        for (int i = 0; i < Bands; i++)
        {
            _bandSeeds[i] = DedupeHash.SplitMix(ref state);
        }
        RowsPerBand = spec.Fuzzy.Enabled ? BandRows(spec.Fuzzy.Threshold) : 0;
    }

    /// <summary>MinHash values in each band, chosen from the threshold so that a pair at the threshold shares a band
    /// with a probability of at least 0.995 (1 - (1 - t^r)^8), as many as that allows (fewer candidates).</summary>
    public int RowsPerBand { get; }

    /// <summary>The most values a band can hold for a threshold while a pair at it is still found 99.5% of the time.</summary>
    public static int BandRows(double threshold)
    {
        int best = 1;
        for (int r = 1; r * Bands <= Permutations; r++)
        {
            if (1 - Math.Pow(1 - Math.Pow(threshold, r), Bands) >= 0.995)
            {
                best = r;
            }
        }
        return best;
    }

    /// <summary>The chance that a pair of rows with this Jaccard similarity shares at least one band.</summary>
    public double CandidateChance(double jaccard) => 1 - Math.Pow(1 - Math.Pow(jaccard, RowsPerBand), Bands);

    /// <summary>The compared text of a row, normalised.</summary>
    public string Text(Row row)
    {
        var n = _spec.Normalise;
        if (_template is not null)
        {
            return Normalise(_template.Render(f => row[RuleEngine.ColumnName(f)]), n);
        }
        _builder.Clear();
        if (_fields.Length > 0)
        {
            for (int i = 0; i < _fields.Length; i++)
            {
                if (i > 0)
                {
                    _builder.Append(Separator);
                }
                _builder.Append(Normalise(row[_fields[i]], n));
            }
        }
        else
        {
            var values = row.Values;
            for (int i = 0; i < values.Count; i++)
            {
                if (i > 0)
                {
                    _builder.Append(Separator);
                }
                _builder.Append(Normalise(values[i], n));
            }
        }
        return _builder.ToString();
    }

    /// <summary>A value as compared: NFKC, then lower case, then punctuation removed, then runs of white space as one
    /// space with none at the ends, each when asked for. Null is empty.</summary>
    public static string Normalise(string? value, DedupeNormalise n)
    {
        if (string.IsNullOrEmpty(value))
        {
            return "";
        }
        string s = value;
        if (n.Unicode)
        {
            try
            {
                if (!s.IsNormalized(NormalizationForm.FormKC))
                {
                    s = s.Normalize(NormalizationForm.FormKC);
                }
            }
            catch (ArgumentException)
            {
                // Text with a lone surrogate cannot be normalised; it is compared as it is.
            }
        }
        if (n.Case)
        {
            s = s.ToLowerInvariant();
        }
        if (!n.Whitespace && !n.Punctuation)
        {
            return s;
        }
        var b = new StringBuilder(s.Length);
        bool space = false;
        foreach (char c in s)
        {
            if (n.Punctuation && char.IsPunctuation(c))
            {
                continue;
            }
            if (n.Whitespace && char.IsWhiteSpace(c))
            {
                space = b.Length > 0;
                continue;
            }
            if (space)
            {
                b.Append(' ');
                space = false;
            }
            b.Append(c);
        }
        return b.ToString();
    }

    /// <summary>The 128-bit hash of a compared text.</summary>
    public static Hash128 Fingerprint(string text) => DedupeHash.Murmur3(text.AsSpan());

    /// <summary>
    /// The MinHash of the text's shingles into <paramref name="mins"/> (<see cref="Permutations"/> values): for each
    /// of 128 fixed hash functions, the smallest value over the shingles. False when the text has no shingle (it is
    /// empty), which leaves it out of fuzzy matching. Words: runs of characters between white space, the column
    /// separator a word of its own; a text of fewer words than the size is one shingle. Characters: every window of
    /// the size.
    /// </summary>
    public bool MinHash(string text, Span<ulong> mins)
    {
        mins.Fill(ulong.MaxValue);
        int size = Math.Max(1, _spec.Fuzzy.Size);
        bool any = false;
        if (_spec.Fuzzy.Shingle == "chars")
        {
            if (text.Length == 0)
            {
                return false;
            }
            if (text.Length <= size)
            {
                Add(DedupeHash.Hash64(text), mins);
                return true;
            }
            for (int i = 0; i + size <= text.Length; i++)
            {
                Add(DedupeHash.Hash64(text.AsSpan(i, size)), mins);
            }
            return true;
        }
        _tokens.Clear();
        int start = -1;
        for (int i = 0; i <= text.Length; i++)
        {
            char c = i < text.Length ? text[i] : ' ';
            bool boundary = c == Separator || char.IsWhiteSpace(c);
            if (!boundary)
            {
                if (start < 0)
                {
                    start = i;
                }
                continue;
            }
            if (start >= 0)
            {
                _tokens.Add(DedupeHash.Hash64(text.AsSpan(start, i - start)));
                start = -1;
            }
            if (c == Separator)
            {
                _tokens.Add(0x51ED270B27C2A5F1UL);
            }
        }
        int count = _tokens.Count;
        if (count == 0)
        {
            return false;
        }
        int windows = Math.Max(1, count - size + 1);
        int width = Math.Min(size, count);
        for (int w = 0; w < windows; w++)
        {
            ulong h = 0;
            for (int j = 0; j < width; j++)
            {
                h = BitOperations.RotateLeft(h * 0x9E3779B97F4A7C15UL, 31) ^ _tokens[w + j];
            }
            Add(DedupeHash.Mix(h + (ulong)width), mins);
            any = true;
        }
        return any;
    }

    private void Add(ulong x, Span<ulong> mins)
    {
        var a = _a;
        var b = _b;
        for (int i = 0; i < mins.Length; i++)
        {
            ulong v = (x ^ b[i]) * a[i];
            if (v < mins[i])
            {
                mins[i] = v;
            }
        }
    }

    /// <summary>The b-bit signature kept for a row: the low byte of each MinHash value.</summary>
    public static void Signature(ReadOnlySpan<ulong> mins, Span<byte> signature)
    {
        for (int i = 0; i < mins.Length; i++)
        {
            signature[i] = (byte)mins[i];
        }
    }

    /// <summary>The band keys of a MinHash (32 bits each, never 0): band i hashes values i·r to i·r + r - 1.</summary>
    public void BandKeys(ReadOnlySpan<ulong> mins, Span<uint> keys)
    {
        int r = RowsPerBand;
        for (int band = 0; band < Bands; band++)
        {
            ulong h = _bandSeeds[band];
            for (int j = 0; j < r; j++)
            {
                h = DedupeHash.Mix(h ^ mins[band * r + j]);
            }
            uint key = (uint)(h >> 32);
            keys[band] = key == 0 ? 1u : key;
        }
    }

    /// <summary>
    /// The Jaccard similarity two signatures estimate: the share of the 128 bytes that agree, less the 1 in 256 that
    /// agree by chance, scaled back (b-bit MinHash, Li and König). Between 0 and 1.
    /// </summary>
    public static double Similarity(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        int agree = 0;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] == b[i])
            {
                agree++;
            }
        }
        const double chance = 1.0 / 256;
        double j = ((double)agree / a.Length - chance) / (1 - chance);
        return Math.Clamp(j, 0, 1);
    }
}
