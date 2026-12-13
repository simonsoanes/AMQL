namespace Ormesh;

/// <summary>
/// Ormesh to the syntax tree, by synthesis: every reading a written word can have is found by building the
/// forms of the roots it can start with, the readings are assembled into a sentence (GRAMMAR section 10 read
/// backwards), and a sentence counts only when it is written back as exactly the input.
/// </summary>
internal static class Analyzer
{
    private enum Kind { Noun, Adjective, Numeral, Verb, Participle }

    private sealed class Reading
    {
        public Kind Kind;
        public Root Root = null!;
        public Number Form;
        public Agreement? Possessor;
        public int Value;
        public Tense Tense;
        public bool Negative;
        public Evidential Evidential;
        public Agreement? Prefix;
        public Agreement Suffix;
        public bool HeadIsSubject;
        public bool Clitic;
        public bool Genitive;
    }

    private static readonly string?[] Cases = { null, Generator.Ergative, Generator.Accusative, Generator.Genitive };
    private static readonly Number[] Numbers = { Number.Singular, Number.Dual, Number.Plural };
    private static readonly Tense[] Tenses = { Tense.Present, Tense.Past, Tense.Future };
    private static readonly Evidential[] Evidentials = { Evidential.Direct, Evidential.Reported, Evidential.Inferred };
    private static Dictionary<string, List<Reading>>? _numerals;
    internal static int LastResultCount;

    public static Sentence Analyze(string text)
    {
        var words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length == 0)
        {
            throw new FormatException("empty sentence");
        }
        var readings = new List<List<Reading>>();
        for (int i = 0; i < words.Length; i++)
        {
            var found = new List<Reading>();
            Read(words[i], false, found);
            if (i == 0)
            {
                Read(words[i], true, found);
            }
            if (found.Count == 0)
            {
                throw new FormatException("'" + words[i] + "' is not a word");
            }
            readings.Add(found);
        }
        var results = new List<Sentence>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        Combine(readings, new Reading[words.Length], 0, text, results, seen);
        if (results.Count == 0)
        {
            throw new FormatException("the words do not make a sentence");
        }
        LastResultCount = results.Count;
        return results[0];
    }

    private static void Combine(List<List<Reading>> readings, Reading[] chosen, int index, string text, List<Sentence> results, HashSet<string> seen)
    {
        if (index == chosen.Length)
        {
            var sentence = Assemble(chosen);
            if (sentence is null)
            {
                return;
            }
            string back;
            try
            {
                back = Generator.Render(sentence);
            }
            catch (FormatException)
            {
                return;
            }
            if (back == text && seen.Add(EnglishWriter.Write(sentence)))
            {
                results.Add(sentence);
            }
            return;
        }
        foreach (var reading in readings[index])
        {
            chosen[index] = reading;
            Combine(readings, chosen, index + 1, text, results, seen);
        }
    }

    // ---- words ----

    private static bool StartsWithStem(string word, string? stem)
    {
        if (stem is null)
        {
            return false;
        }
        var segments = Phonology.Segments(stem);
        int length = 0;
        for (int i = 0; i < segments.Count - 1; i++)
        {
            length += segments[i].Length;
        }
        return word.Length >= length && string.CompareOrdinal(word, 0, stem, 0, length) == 0;
    }

    private static bool Written(List<Morph> morphs, string word, bool clitic)
    {
        if (clitic)
        {
            morphs.Add(new Morph("mU"));
        }
        return Phonology.Realise(morphs) == word;
    }

    private static void Read(string word, bool clitic, List<Reading> found)
    {
        foreach (var root in Lexicon.Roots)
        {
            switch (root.Class)
            {
                case WordClass.Noun when StartsWithStem(word, root.Form) || StartsWithStem(word, root.DualStem) || StartsWithStem(word, root.PluralStem):
                    ReadNoun(root, word, clitic, found);
                    break;
                case WordClass.Adjective when StartsWithStem(word, root.Form) || StartsWithStem(word, root.ClassOneStem):
                    foreach (var form in Numbers)
                    {
                        for (int nounClass = 1; nounClass <= 4; nounClass++)
                        {
                            if (Written(Generator.AdjectiveWord(root, nounClass, form), word, clitic))
                            {
                                found.Add(new Reading { Kind = Kind.Adjective, Root = root, Form = form, Clitic = clitic });
                            }
                        }
                    }
                    break;
                case WordClass.Verb:
                    ReadVerb(root, word, clitic, found);
                    break;
            }
        }
        if (_numerals is null)
        {
            _numerals = new Dictionary<string, List<Reading>>(StringComparer.Ordinal);
            for (int value = 3; value <= 215; value++)
            {
                for (int nounClass = 1; nounClass <= 4; nounClass++)
                {
                    for (int c = 0; c < 2; c++)
                    {
                        var morphs = Generator.NumeralWord(value, nounClass);
                        if (c == 1)
                        {
                            morphs.Add(new Morph("mU"));
                        }
                        string written = Phonology.Realise(morphs);
                        if (!_numerals.TryGetValue(written, out var list))
                        {
                            _numerals[written] = list = new List<Reading>();
                        }
                        list.Add(new Reading { Kind = Kind.Numeral, Value = value, Clitic = c == 1 });
                    }
                }
            }
        }
        if (_numerals.TryGetValue(word, out var numerals))
        {
            foreach (var reading in numerals)
            {
                if (reading.Clitic == clitic)
                {
                    found.Add(reading);
                }
            }
        }
    }

    private static void ReadNoun(Root root, string word, bool clitic, List<Reading> found)
    {
        foreach (var form in Numbers)
        {
            for (int p = -1; p < Agreement.All.Length; p++)
            {
                Agreement? possessor = p < 0 ? null : Agreement.All[p];
                foreach (string? caseSuffix in Cases)
                {
                    if (Written(Generator.NounWord(root, form, possessor, caseSuffix), word, clitic))
                    {
                        found.Add(new Reading { Kind = Kind.Noun, Root = root, Form = form, Possessor = possessor, Clitic = clitic, Genitive = caseSuffix == Generator.Genitive });
                    }
                }
            }
        }
    }

    private static void ReadVerb(Root root, string word, bool clitic, List<Reading> found)
    {
        bool possible = false;
        foreach (string? stem in new[] { root.Form, root.PastStem, root.NegativeStem })
        {
            if (stem is null)
            {
                continue;
            }
            var segments = Phonology.Segments(stem);
            string core = string.Concat(segments.Take(segments.Count - 1));
            possible |= word.Contains(core, StringComparison.Ordinal);
        }
        if (!possible)
        {
            return;
        }
        foreach (var tense in Tenses)
        {
            for (int n = 0; n < 2; n++)
            {
                bool negative = n == 1;
                for (int p = root.Transitive ? 0 : -1; p < (root.Transitive ? Agreement.All.Length : 0); p++)
                {
                    Agreement? prefix = p < 0 ? null : Agreement.All[p];
                    var start = Phonology.Segments(Phonology.Realise(Generator.VerbStart(root, tense, negative, prefix)));
                    string core = string.Concat(start.Take(start.Count - 1));
                    if (!word.StartsWith(core, StringComparison.Ordinal))
                    {
                        continue;
                    }
                    for (int h = 0; h < 2; h++)
                    {
                        if (Written(Generator.ParticipleWord(root, tense, negative, h == 1, prefix), word, clitic))
                        {
                            found.Add(new Reading { Kind = Kind.Participle, Root = root, Tense = tense, Negative = negative, HeadIsSubject = h == 1, Prefix = prefix, Clitic = clitic });
                        }
                    }
                    foreach (var evidential in Evidentials)
                    {
                        foreach (var suffix in Agreement.All)
                        {
                            if (Written(Generator.VerbWord(root, tense, negative, evidential, prefix, suffix), word, clitic))
                            {
                                found.Add(new Reading { Kind = Kind.Verb, Root = root, Tense = tense, Negative = negative, Evidential = evidential, Prefix = prefix, Suffix = suffix, Clitic = clitic });
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- sentence ----

    private static NounPhrase PronounPhrase(Agreement agreement) => new() { IsPronoun = true, Person = agreement.Person, Number = agreement.Number };

    private static Sentence? Assemble(Reading[] words)
    {
        // The stack holds finished noun phrases and relative clauses that wait for their head.
        var stack = new List<object>();
        int numeral = 0;
        var adjectives = new List<string>();
        for (int i = 0; i < words.Length; i++)
        {
            var word = words[i];
            if (word.Clitic != (i == 0 && words[0].Clitic))
            {
                return null;
            }
            switch (word.Kind)
            {
                case Kind.Numeral:
                    if (numeral != 0 || adjectives.Count > 0)
                    {
                        return null;
                    }
                    numeral = word.Value;
                    break;
                case Kind.Adjective:
                    adjectives.Add(word.Root.English);
                    break;
                case Kind.Noun:
                    var phrase = new NounPhrase { Noun = word.Root.English, Numeral = numeral, Number = numeral != 0 ? Number.Plural : word.Form, Adjectives = adjectives };
                    numeral = 0;
                    adjectives = new List<string>();
                    if (word.Possessor is { } owner)
                    {
                        if (owner.Person != Person.Third)
                        {
                            phrase.Possessor = PronounPhrase(owner);
                        }
                        else if (stack.Count > 0 && stack[^1] is NounPhrase possessor)
                        {
                            stack.RemoveAt(stack.Count - 1);
                            phrase.Possessor = possessor;
                        }
                        else
                        {
                            return null;
                        }
                    }
                    // A possessor never carries a relative clause: one before it belongs to the possessed noun.
                    if (!word.Genitive && stack.Count > 0 && stack[^1] is RelativeClause clause)
                    {
                        stack.RemoveAt(stack.Count - 1);
                        phrase.Relative = clause;
                    }
                    stack.Add(phrase);
                    break;
                case Kind.Participle:
                    if (numeral != 0 || adjectives.Count > 0)
                    {
                        return null;
                    }
                    var relative = new RelativeClause { Verb = word.Root.English, Tense = word.Tense, Negative = word.Negative, HeadIsSubject = word.HeadIsSubject };
                    if (word.Prefix is { } other)
                    {
                        if (other.Person != Person.Third)
                        {
                            relative.Other = PronounPhrase(other);
                        }
                        else if (stack.Count > 0 && stack[^1] is NounPhrase argument)
                        {
                            stack.RemoveAt(stack.Count - 1);
                            relative.Other = argument;
                        }
                        else
                        {
                            return null;
                        }
                    }
                    stack.Add(relative);
                    break;
                case Kind.Verb:
                    if (i != words.Length - 1 || numeral != 0 || adjectives.Count > 0)
                    {
                        return null;
                    }
                    var sentence = new Sentence { Verb = word.Root.English, Tense = word.Tense, Negative = word.Negative, Evidential = word.Evidential, Question = words[0].Clitic };
                    bool past = word.Tense == Tense.Past;
                    Agreement subject = word.Suffix;
                    Agreement? target = null;
                    if (word.Prefix is { } prefix)
                    {
                        subject = past ? prefix : word.Suffix;
                        target = past ? word.Suffix : prefix;
                    }
                    int next = 0;
                    NounPhrase? Take(Agreement agreement)
                    {
                        if (agreement.Person != Person.Third)
                        {
                            return PronounPhrase(agreement);
                        }
                        return next < stack.Count ? stack[next++] as NounPhrase : null;
                    }
                    var subjectPhrase = Take(subject);
                    if (subjectPhrase is null)
                    {
                        return null;
                    }
                    sentence.Subject = subjectPhrase;
                    if (target is { } t)
                    {
                        sentence.Object = Take(t);
                        if (sentence.Object is null)
                        {
                            return null;
                        }
                    }
                    return next == stack.Count ? sentence : null;
            }
        }
        return null;
    }
}
