using System.Numerics;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Amql.Hf;

/// <summary>
/// A class per token for an n-gram table that hashes normalised text rather
/// than ids: tokens whose text normalises alike share a class, numbered in the
/// order they first appear. The text is a byte-level BPE token's bytes read as
/// UTF-8; it is NFKC, decomposed, stripped of combining marks, lowercased, its
/// runs of blanks made one space, and trimmed (a token that is one space stays
/// one). A token whose bytes are no whole character is its own spelling.
/// </summary>
public static partial class NgramTokenClasses
{
    /// <summary>Every token id's class, and how many there are.</summary>
    public static (int[] Classes, int Count) FromTokenizer(string tokenizerFile)
    {
        var tokens = Vocabulary(tokenizerFile);
        var byteOf = ByteLevelBytes();
        var known = new Dictionary<string, int>(StringComparer.Ordinal);
        var classes = new int[tokens.Length];
        for (int i = 0; i < tokens.Length; i++)
        {
            string text = Text(tokens[i], byteOf);
            string key;
            if (text.Contains('\uFFFD'))
            {
                key = tokens[i];
            }
            else
            {
                string normalised = Normalise(text);
                key = normalised.Length > 0 ? normalised : text;
            }
            if (!known.TryGetValue(key, out int id))
            {
                known[key] = id = known.Count;
            }
            classes[i] = id;
        }
        return (classes, known.Count);
    }

    private static string[] Vocabulary(string tokenizerFile)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(tokenizerFile));
        var root = doc.RootElement;
        var model = root.GetProperty("model");
        if (!root.TryGetProperty("decoder", out var decoder) || decoder.ValueKind != JsonValueKind.Object ||
            decoder.GetProperty("type").GetString() != "ByteLevel")
        {
            throw new ModelConfigException($"'{tokenizerFile}': token classes are defined for a byte-level tokenizer");
        }
        var byId = new Dictionary<int, string>();
        foreach (var entry in model.GetProperty("vocab").EnumerateObject())
        {
            byId[entry.Value.GetInt32()] = entry.Name;
        }
        if (root.TryGetProperty("added_tokens", out var added))
        {
            foreach (var token in added.EnumerateArray())
            {
                byId[token.GetProperty("id").GetInt32()] = token.GetProperty("content").GetString()!;
            }
        }
        var tokens = new string[byId.Count];
        for (int i = 0; i < tokens.Length; i++)
        {
            tokens[i] = byId.TryGetValue(i, out var t) ? t
                : throw new ModelConfigException($"'{tokenizerFile}' has {byId.Count} tokens but none with id {i}");
        }
        return tokens;
    }

    /// <summary>The byte each character of a byte-level token stands for.</summary>
    private static Dictionary<char, byte> ByteLevelBytes()
    {
        var map = new Dictionary<char, byte>();
        int next = 256;
        for (int b = 0; b < 256; b++)
        {
            bool printable = b is >= '!' and <= '~' or >= 0xA1 and <= 0xAC or >= 0xAE and <= 0xFF;
            map[(char)(printable ? b : next++)] = (byte)b;
        }
        return map;
    }

    private static string Text(string token, Dictionary<char, byte> byteOf)
    {
        var bytes = new byte[token.Length];
        for (int i = 0; i < token.Length; i++)
        {
            if (!byteOf.TryGetValue(token[i], out bytes[i]))
            {
                return token;   // an added token, spelt as it is
            }
        }
        return Encoding.UTF8.GetString(bytes);
    }

    [GeneratedRegex("[ \t\r\n]+")]
    private static partial Regex Blanks();

    private static string Normalise(string text)
    {
        var kept = new StringBuilder(text.Length);
        foreach (var rune in text.Normalize(NormalizationForm.FormKC).Normalize(NormalizationForm.FormD).EnumerateRunes())
        {
            if (Rune.GetUnicodeCategory(rune) is not (System.Globalization.UnicodeCategory.NonSpacingMark or
                System.Globalization.UnicodeCategory.SpacingCombiningMark or System.Globalization.UnicodeCategory.EnclosingMark))
            {
                kept.Append(Rune.ToLowerInvariant(rune));
            }
        }
        string one = Blanks().Replace(kept.ToString(), " ");
        return one == " " ? one : one.Trim();
    }
}

/// <summary>NumPy's <c>default_rng(seed).integers(0, bound, dtype=int64)</c>:
/// PCG64 seeded through SeedSequence, bounded by Lemire's method. For tables
/// whose constants a checkpoint defines as that generator's output.</summary>
internal sealed class NumpyGenerator
{
    private static readonly UInt128 Multiplier = new(0x2360ED051FC65DA4UL, 0x4385DF649FCCF645UL);
    private UInt128 _state;
    private readonly UInt128 _increment;

    public NumpyGenerator(ulong seed)
    {
        var words = SeedWords(seed);
        var initial = new UInt128(words[0], words[1]);
        _increment = (new UInt128(words[2], words[3]) << 1) | UInt128.One;
        Step();
        _state += initial;
        Step();
    }

    private void Step() => _state = unchecked(_state * Multiplier + _increment);

    private ulong Next()
    {
        Step();
        ulong high = (ulong)(_state >> 64), low = (ulong)_state;
        return BitOperations.RotateRight(high ^ low, (int)(high >> 58));
    }

    /// <summary>One value of [0, bound), for a bound of more than 32 bits.</summary>
    public long Integer(long bound)
    {
        ulong range = (ulong)bound;
        if (range <= uint.MaxValue)
        {
            throw new ArgumentOutOfRangeException(nameof(bound), "a bound of 32 bits or fewer draws differently");
        }
        ulong high = Math.BigMul(Next(), range, out ulong low);
        if (low < range)
        {
            ulong threshold = unchecked(0UL - range) % range;
            while (low < threshold)
            {
                high = Math.BigMul(Next(), range, out low);
            }
        }
        return (long)high;
    }

    // SeedSequence(seed).generate_state(4, uint64) with a pool of four words.
    private static ulong[] SeedWords(ulong seed)
    {
        unchecked
        {
            uint hash = 0x43B0D7E5;
            uint HashMix(uint value)
            {
                value ^= hash;
                hash *= 0x931E8875;
                value *= hash;
                return value ^ (value >> 16);
            }
            static uint Mix(uint x, uint y)
            {
                uint r = 0xCA01F9DD * x - 0x4973F715 * y;
                return r ^ (r >> 16);
            }
            var pool = new uint[4];
            uint[] entropy = seed >> 32 == 0 ? [(uint)seed] : [(uint)seed, (uint)(seed >> 32)];
            for (int i = 0; i < 4; i++)
            {
                pool[i] = HashMix(i < entropy.Length ? entropy[i] : 0);
            }
            for (int from = 0; from < 4; from++)
            {
                for (int to = 0; to < 4; to++)
                {
                    if (from != to)
                    {
                        pool[to] = Mix(pool[to], HashMix(pool[from]));
                    }
                }
            }
            uint outHash = 0x8B51F9DD;
            var state = new uint[8];
            for (int i = 0; i < 8; i++)
            {
                uint value = pool[i % 4] ^ outHash;
                outHash *= 0x58F38DED;
                value *= outHash;
                state[i] = value ^ (value >> 16);
            }
            return Enumerable.Range(0, 4).Select(i => state[2 * i] | ((ulong)state[2 * i + 1] << 32)).ToArray();
        }
    }
}
