namespace Ormesh;

/// <summary>What a verb, a participle or a possessed noun cross-references: person, number and, for a noun, its class.</summary>
internal readonly record struct Agreement(Person Person, Number Number, int NounClass)
{
    public static Agreement Of(NounPhrase phrase) => phrase.IsPronoun
        ? new Agreement(phrase.Person, phrase.Number, 0)
        : new Agreement(Person.Third, phrase.Number, Generator.Noun(phrase.Noun).NounClass);

    public static readonly Agreement[] All = BuildAll();

    private static Agreement[] BuildAll()
    {
        var all = new List<Agreement>
        {
            new(Person.First, Number.Singular, 0), new(Person.First, Number.Dual, 0), new(Person.First, Number.Plural, 0),
            new(Person.Second, Number.Singular, 0), new(Person.Second, Number.Dual, 0), new(Person.Second, Number.Plural, 0),
            new(Person.Inclusive, Number.Dual, 0), new(Person.Inclusive, Number.Plural, 0),
        };
        for (int nounClass = 1; nounClass <= 4; nounClass++)
        {
            all.Add(new(Person.Third, Number.Singular, nounClass));
            all.Add(new(Person.Third, Number.Dual, nounClass));
            all.Add(new(Person.Third, Number.Plural, nounClass));
        }
        return all.ToArray();
    }
}

/// <summary>English syntax tree to Ormesh (GRAMMAR sections 5 to 11).</summary>
internal static class Generator
{
    public const string Ergative = "Ok", Accusative = "Ab", Genitive = "Ozh";
    private static readonly string[] ClassSuffix = { "", "On", "i", "A", "Ogh" };

    public static Root Noun(string english) => Lexicon.FindEnglish(WordClass.Noun, english) ?? throw new FormatException("unknown noun " + english);

    public static Root Verb(string english) => Lexicon.FindEnglish(WordClass.Verb, english) ?? throw new FormatException("unknown verb " + english);

    public static Root Adjective(string english) => Lexicon.FindEnglish(WordClass.Adjective, english) ?? throw new FormatException("unknown adjective " + english);

    private static void AddNumber(List<Morph> word, Number number)
    {
        if (number == Number.Dual)
        {
            word.Add(new Morph("Uk"));
        }
        else if (number == Number.Plural)
        {
            word.Add(new Morph("Ar"));
        }
    }

    private static void AddSuffixSeries(List<Morph> word, Agreement agreement)
    {
        word.Add(new Morph(agreement.Person switch
        {
            Person.First => "Un",
            Person.Second => "Ath",
            Person.Inclusive => "Ol",
            _ => agreement.NounClass switch { 1 => "Os", 2 => "Ur", 3 => "At", _ => "Uv" },
        }));
        AddNumber(word, agreement.Number);
    }

    private static void AddPrefixSeries(List<Morph> word, Agreement agreement)
    {
        if (agreement.Number == Number.Dual)
        {
            word.Add(new Morph("ki", prefix: true));
        }
        else if (agreement.Number == Number.Plural)
        {
            word.Add(new Morph("zhA", prefix: true));
        }
        word.Add(new Morph(agreement.Person switch
        {
            Person.First => "nA",
            Person.Second => "thA",
            Person.Inclusive => "lO",
            _ => agreement.NounClass switch { 1 => "sO", 2 => "rU", 3 => "tA", _ => "vU" },
        }, prefix: true));
    }

    public static List<Morph> NounWord(Root noun, Number form, Agreement? possessor, string? caseSuffix)
    {
        var word = new List<Morph>();
        if (form == Number.Dual && noun.DualStem is not null)
        {
            word.Add(new Morph(noun.DualStem));
        }
        else if (form == Number.Plural && noun.PluralStem is not null)
        {
            word.Add(new Morph(noun.PluralStem));
        }
        else
        {
            word.Add(new Morph(noun.Form, noLenition: noun.NoLenition));
            AddNumber(word, form);
        }
        if (possessor is { } owner)
        {
            AddSuffixSeries(word, owner);
        }
        if (caseSuffix is not null)
        {
            word.Add(new Morph(caseSuffix));
        }
        return word;
    }

    public static List<Morph> AdjectiveWord(Root adjective, int nounClass, Number form)
    {
        var word = new List<Morph>();
        if (nounClass == 1 && adjective.ClassOneStem is not null)
        {
            word.Add(new Morph(adjective.ClassOneStem));
        }
        else
        {
            word.Add(new Morph(adjective.Form, noLenition: adjective.NoLenition));
        }
        word.Add(new Morph(ClassSuffix[nounClass]));
        AddNumber(word, form);
        return word;
    }

    private static string Digit(int value)
    {
        foreach (var root in Lexicon.Roots)
        {
            if (root.Class == WordClass.Numeral && root.Value == value)
            {
                return root.Form;
            }
        }
        throw new FormatException("no numeral root for " + value);
    }

    public static List<Morph> NumeralWord(int value, int nounClass)
    {
        var word = new List<Morph>();
        int units = value % 6, sixes = value / 6 % 6, grosses = value / 36;
        if (units > 0)
        {
            word.Add(new Morph(Digit(units)));
            if (sixes > 0 || grosses > 0)
            {
                word.Add(new Morph("Ul"));
            }
        }
        if (sixes > 0)
        {
            if (sixes > 1)
            {
                word.Add(new Morph(Digit(sixes)));
            }
            word.Add(new Morph(Digit(6)));
        }
        if (grosses > 0)
        {
            if (grosses > 1)
            {
                word.Add(new Morph(Digit(grosses)));
            }
            word.Add(new Morph(Digit(36)));
        }
        word.Add(new Morph(ClassSuffix[nounClass]));
        return word;
    }

    private static void AddVerbStem(List<Morph> word, Root verb, Tense tense, bool negative)
    {
        if (negative && verb.NegativeStem is not null)
        {
            word.Add(new Morph(verb.NegativeStem));
        }
        else if (tense == Tense.Past && verb.PastStem is not null)
        {
            word.Add(new Morph(verb.PastStem));
        }
        else
        {
            word.Add(new Morph(verb.Form, noLenition: verb.NoLenition));
        }
        if (tense == Tense.Past)
        {
            word.Add(new Morph("Ad"));
        }
        else if (tense == Tense.Future)
        {
            word.Add(new Morph("Ush"));
        }
        if (negative)
        {
            word.Add(new Morph("ky"));
        }
    }

    /// <summary>The verb up to and including its stem: enough to tell which prefixes a written word can have.</summary>
    public static List<Morph> VerbStart(Root verb, Tense tense, bool negative, Agreement? prefix)
    {
        var word = new List<Morph>();
        if (prefix is { } p)
        {
            AddPrefixSeries(word, p);
        }
        AddVerbStem(word, verb, tense, negative);
        return word;
    }

    public static List<Morph> VerbWord(Root verb, Tense tense, bool negative, Evidential evidential, Agreement? prefix, Agreement suffix)
    {
        var word = VerbStart(verb, tense, negative, prefix);
        if (evidential == Evidential.Reported)
        {
            word.Add(new Morph("she"));
        }
        else if (evidential == Evidential.Inferred)
        {
            word.Add(new Morph("Om"));
        }
        AddSuffixSeries(word, suffix);
        return word;
    }

    public static List<Morph> ParticipleWord(Root verb, Tense tense, bool negative, bool headIsSubject, Agreement? prefix)
    {
        var word = VerbStart(verb, tense, negative, prefix);
        word.Add(new Morph(headIsSubject ? "ith" : "Akh"));
        return word;
    }

    private static void AddPhrase(List<List<Morph>> words, NounPhrase phrase, string? caseSuffix)
    {
        if (phrase.IsPronoun)
        {
            return;
        }
        var noun = Noun(phrase.Noun);
        if (phrase.Relative is { } clause)
        {
            var verb = Verb(clause.Verb);
            Agreement? prefix = null;
            if (verb.Transitive)
            {
                var other = clause.Other ?? throw new FormatException("the clause lacks an argument");
                bool past = clause.Tense == Tense.Past;
                // The other argument is the object when the head is the subject, and the subject otherwise.
                string? otherCase = clause.HeadIsSubject ? (past ? null : Accusative) : (past ? Ergative : null);
                AddPhrase(words, other, otherCase);
                prefix = Agreement.Of(other);
            }
            words.Add(ParticipleWord(verb, clause.Tense, clause.Negative, clause.HeadIsSubject, prefix));
        }
        Agreement? owner = null;
        if (phrase.Possessor is { } possessor)
        {
            AddPhrase(words, possessor, Genitive);
            owner = Agreement.Of(possessor);
        }
        Number form = phrase.Numeral != 0 ? Number.Singular : phrase.Number;
        if (phrase.Numeral != 0)
        {
            words.Add(NumeralWord(phrase.Numeral, noun.NounClass));
        }
        foreach (string adjective in phrase.Adjectives)
        {
            words.Add(AdjectiveWord(Adjective(adjective), noun.NounClass, form));
        }
        words.Add(NounWord(noun, form, owner, caseSuffix));
    }

    public static string Render(Sentence sentence)
    {
        var verb = Verb(sentence.Verb);
        var words = new List<List<Morph>>();
        bool past = sentence.Tense == Tense.Past;
        var subject = Agreement.Of(sentence.Subject);
        if (verb.Transitive)
        {
            var target = sentence.Object ?? throw new FormatException("the verb needs an object");
            AddPhrase(words, sentence.Subject, past ? Ergative : null);
            AddPhrase(words, target, past ? null : Accusative);
            var objectAgreement = Agreement.Of(target);
            words.Add(past
                ? VerbWord(verb, sentence.Tense, sentence.Negative, sentence.Evidential, subject, objectAgreement)
                : VerbWord(verb, sentence.Tense, sentence.Negative, sentence.Evidential, objectAgreement, subject));
        }
        else
        {
            AddPhrase(words, sentence.Subject, null);
            words.Add(VerbWord(verb, sentence.Tense, sentence.Negative, sentence.Evidential, null, subject));
        }
        if (sentence.Question)
        {
            words[0].Add(new Morph("mU"));
        }
        var written = new List<string>();
        foreach (var word in words)
        {
            written.Add(Phonology.Realise(word));
        }
        return string.Join(" ", written);
    }
}
