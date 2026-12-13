using System.Text;

namespace Ormesh;

/// <summary>One morpheme in its underlying form: A, O and U are the harmonising vowels.</summary>
internal sealed class Morph
{
    public readonly string Text;
    public readonly bool Prefix;
    public readonly bool NoLenition;

    public Morph(string text, bool prefix = false, bool noLenition = false)
    {
        Text = text;
        Prefix = prefix;
        NoLenition = noLenition;
    }
}

/// <summary>GRAMMAR sections 2 to 4: segments, vowel harmony, then the seven sandhi rules in order.</summary>
internal static class Phonology
{
    public static List<string> Segments(string text)
    {
        var segments = new List<string>();
        for (int i = 0; i < text.Length; i++)
        {
            if (i + 1 < text.Length && text[i + 1] == 'h')
            {
                segments.Add(text.Substring(i, 2));
                i++;
            }
            else
            {
                segments.Add(text[i].ToString());
            }
        }
        return segments;
    }

    public static bool IsVowel(string segment) => segment.Length == 1 && "aeiouy".Contains(segment[0]);

    private static readonly string[] Voiceless = { "p", "t", "k", "f", "s", "sh", "th", "kh" };
    private static readonly string[] Voiced = { "b", "d", "g", "v", "z", "zh", "dh", "gh" };

    private static bool IsObstruent(string segment) => segment == "ch" || Array.IndexOf(Voiceless, segment) >= 0 || Array.IndexOf(Voiced, segment) >= 0;

    private static bool IsVoiced(string segment) => Array.IndexOf(Voiced, segment) >= 0;

    private static string WithVoice(string segment, bool voiced)
    {
        int index = Array.IndexOf(voiced ? Voiceless : Voiced, segment);
        return index < 0 ? segment : (voiced ? Voiced : Voiceless)[index];
    }

    private static char Harmonise(char vowel, bool dark) => vowel switch
    {
        'A' => dark ? 'a' : 'e',
        'O' => dark ? 'o' : 'e',
        _ => dark ? 'u' : 'i',
    };

    private static bool IsHarmonising(char c) => c is 'A' or 'O' or 'U';

    public static string Realise(List<Morph> morphs)
    {
        // Harmony. Prefixes take the class of the first vowel of the stem that is not i.
        int rootIndex = 0;
        while (morphs[rootIndex].Prefix)
        {
            rootIndex++;
        }
        bool prefixDark = false;
        foreach (char c in morphs[rootIndex].Text)
        {
            if (c is 'a' or 'o' or 'u' or 'y' or 'e')
            {
                prefixDark = c != 'e';
                break;
            }
        }
        var texts = new List<string>();
        var left = new StringBuilder();
        for (int m = 0; m < morphs.Count; m++)
        {
            var resolved = new StringBuilder();
            foreach (char c in morphs[m].Text)
            {
                char written = c;
                if (IsHarmonising(c))
                {
                    bool dark = prefixDark;
                    if (m > rootIndex)
                    {
                        dark = false;
                        for (int i = left.Length - 1; i >= 0; i--)
                        {
                            char v = left[i];
                            if (v is 'a' or 'o' or 'u' or 'y' or 'e')
                            {
                                dark = v != 'e';
                                break;
                            }
                        }
                    }
                    written = Harmonise(c, dark);
                }
                resolved.Append(written);
                left.Append(written);
            }
            texts.Add(resolved.ToString());
        }

        var parts = new List<List<string>>();
        foreach (string text in texts)
        {
            parts.Add(Segments(text));
        }
        int last = parts.Count - 1;
        // 1. Hiatus.
        for (int b = 0; b < last; b++)
        {
            if (IsVowel(parts[b][^1]) && IsVowel(parts[b + 1][0]))
            {
                parts[b + 1].Insert(0, parts[b + 1][0] is "e" or "i" ? "j" : "w");
            }
        }
        // 2. Palatalisation.
        for (int b = 0; b < last; b++)
        {
            if (parts[b + 1][0] == "i")
            {
                parts[b][^1] = parts[b][^1] switch { "t" or "k" => "ch", "d" or "g" or "z" => "zh", "s" => "sh", var other => other };
            }
        }
        // 3. Lenition.
        for (int b = 0; b < last; b++)
        {
            var part = parts[b];
            if (part[^1] is "p" or "t" or "k" && part.Count >= 2 && IsVowel(part[^2]) && IsVowel(parts[b + 1][0]) && !morphs[b].NoLenition)
            {
                part[^1] = WithVoice(part[^1], true);
            }
        }
        // 4. Voicing assimilation.
        for (int b = 0; b < last; b++)
        {
            if (IsObstruent(parts[b][^1]) && IsObstruent(parts[b + 1][0]))
            {
                parts[b][^1] = WithVoice(parts[b][^1], IsVoiced(parts[b + 1][0]));
            }
        }
        // 5. Nasal assimilation.
        for (int b = 0; b < last; b++)
        {
            if (parts[b][^1] == "n" && parts[b + 1][0] is "p" or "b" or "m")
            {
                parts[b][^1] = "m";
            }
        }
        // 6. Identical consonants.
        for (int b = 0; b < last; b++)
        {
            string final = parts[b][^1];
            if (final == parts[b + 1][0] && !IsVowel(final))
            {
                string fricative = final switch { "p" => "f", "t" => "th", "k" => "kh", "b" => "v", "d" => "dh", "g" => "gh", _ => "" };
                if (fricative.Length > 0)
                {
                    parts[b][^1] = fricative;
                }
                else
                {
                    parts[b].RemoveAt(parts[b].Count - 1);
                }
            }
        }
        // 7. Final devoicing.
        parts[last][^1] = WithVoice(parts[last][^1], false);

        var word = new StringBuilder();
        foreach (var part in parts)
        {
            foreach (string segment in part)
            {
                word.Append(segment);
            }
        }
        return word.ToString();
    }
}
