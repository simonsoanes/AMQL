using System.Text;

namespace Ormesh;

/// <summary>Writes a Sentence as the one sentence of the English subset that EnglishParser reads back as it.</summary>
public static class EnglishWriter
{
    public static string Write(Sentence sentence)
    {
        var words = new List<string>();
        var verb = Verb(sentence.Verb);
        bool third = EnglishParser.IsThirdSingular(sentence.Subject);
        if (sentence.Question)
        {
            words.Add(sentence.Tense switch { Tense.Past => "did", Tense.Future => "will", _ => third ? "does" : "do" });
            NounPhrase(words, sentence.Subject, subject: true);
            if (sentence.Negative)
            {
                words.Add("not");
            }
            words.Add(verb.English);
        }
        else
        {
            NounPhrase(words, sentence.Subject, subject: true);
            VerbGroup(words, verb, sentence.Tense, sentence.Negative, third);
        }
        if (verb.Transitive)
        {
            NounPhrase(words, sentence.Object ?? throw new FormatException("'" + verb.English + "' needs an object"), subject: false);
        }
        var text = new StringBuilder(string.Join(" ", words));
        text[0] = char.ToUpperInvariant(text[0]);
        text.Append(sentence.Evidential switch { Evidential.Reported => ", reportedly", Evidential.Inferred => ", apparently", _ => "" });
        text.Append(sentence.Question ? '?' : '.');
        return text.ToString();
    }

    private static Root Verb(string english) =>
        Lexicon.FindEnglish(WordClass.Verb, english) ?? throw new FormatException("unknown verb '" + english + "'");

    private static void VerbGroup(List<string> words, Root verb, Tense tense, bool negative, bool thirdSingular)
    {
        switch (tense)
        {
            case Tense.Past when negative: words.Add("did"); words.Add("not"); words.Add(verb.English); break;
            case Tense.Past: words.Add(verb.EnglishPast); break;
            case Tense.Future:
                words.Add("will");
                if (negative)
                {
                    words.Add("not");
                }
                words.Add(verb.English);
                break;
            default:
                if (negative)
                {
                    words.Add(thirdSingular ? "does" : "do");
                    words.Add("not");
                    words.Add(verb.English);
                }
                else
                {
                    words.Add(thirdSingular ? verb.EnglishThird : verb.English);
                }
                break;
        }
    }

    private static string Tag(NounPhrase pronoun) => (pronoun.Person, pronoun.Number) switch
    {
        (Person.Second, Number.Singular) => "(singular)",
        (Person.Second, Number.Dual) => "(dual)",
        (Person.Second, Number.Plural) => "(plural)",
        (Person.Inclusive, Number.Dual) => "(dual inclusive)",
        (Person.Inclusive, Number.Plural) => "(inclusive)",
        (Person.First, Number.Dual) => "(dual exclusive)",
        (Person.First, Number.Plural) => "(exclusive)",
        _ => throw new FormatException("no such pronoun"),
    };

    private static void Pronoun(List<string> words, NounPhrase pronoun, string singular, string plural, string second)
    {
        if (pronoun.Person == Person.First && pronoun.Number == Number.Singular)
        {
            words.Add(singular);
            return;
        }
        words.Add(pronoun.Person == Person.Second ? second : plural);
        words.Add(Tag(pronoun));
    }

    private static void NounPhrase(List<string> words, NounPhrase phrase, bool subject, bool possessive = false)
    {
        if (phrase.IsPronoun)
        {
            if (subject)
            {
                Pronoun(words, phrase, "I", "we", "you");
            }
            else
            {
                Pronoun(words, phrase, "me", "us", "you");
            }
            return;
        }
        if (phrase.Possessor is null)
        {
            words.Add("the");
        }
        else if (phrase.Possessor.IsPronoun)
        {
            Pronoun(words, phrase.Possessor, "my", "our", "your");
        }
        else
        {
            NounPhrase(words, phrase.Possessor, subject: true, possessive: true);
        }
        if (phrase.Numeral != 0)
        {
            words.Add(phrase.Numeral.ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
        else if (phrase.Number == Number.Dual)
        {
            words.Add("two");
        }
        words.AddRange(phrase.Adjectives);
        var noun = Lexicon.FindEnglish(WordClass.Noun, phrase.Noun) ?? throw new FormatException("unknown noun '" + phrase.Noun + "'");
        string form = phrase.Number == Number.Singular ? noun.English : noun.EnglishPlural;
        if (possessive)
        {
            form += form.EndsWith('s') ? "'" : "'s";
        }
        words.Add(form);
        if (phrase.Relative is { } clause)
        {
            words.Add("that");
            var verb = Verb(clause.Verb);
            if (clause.HeadIsSubject)
            {
                VerbGroup(words, verb, clause.Tense, clause.Negative, EnglishParser.IsThirdSingular(phrase));
                if (verb.Transitive)
                {
                    NounPhrase(words, clause.Other ?? throw new FormatException("'" + verb.English + "' needs an object"), subject: false);
                }
            }
            else
            {
                var other = clause.Other ?? throw new FormatException("the clause needs a subject");
                NounPhrase(words, other, subject: true);
                VerbGroup(words, verb, clause.Tense, clause.Negative, EnglishParser.IsThirdSingular(other));
            }
        }
    }
}
