namespace Ormesh;

/// <summary>
/// English subset to Ormesh and back. So far only the simplest sentences: a bare singular noun and an
/// intransitive verb in the present ("The man sings."), word for word.
/// </summary>
public static class Translator
{
    public static string ToOrmesh(string english)
    {
        var sentence = EnglishParser.Parse(english);
        var subject = sentence.Subject;
        if (sentence.Question || sentence.Negative || sentence.Tense != Tense.Present || sentence.Evidential != Evidential.Direct
            || sentence.Object is not null || subject.IsPronoun || subject.Number != Number.Singular || subject.Adjectives.Count > 0
            || subject.Possessor is not null || subject.Relative is not null)
        {
            throw new NotSupportedException("only the simplest sentences are translated so far");
        }
        var noun = Lexicon.FindEnglish(WordClass.Noun, subject.Noun)!;
        var verb = Lexicon.FindEnglish(WordClass.Verb, sentence.Verb)!;
        return noun.Form + " " + verb.Form + ThirdPerson(verb.Form, noun.NounClass);
    }

    public static string ToEnglish(string ormesh)
    {
        var words = ormesh.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length == 2)
        {
            foreach (var noun in Lexicon.Roots)
            {
                if (noun.Class != WordClass.Noun || noun.Form != words[0])
                {
                    continue;
                }
                foreach (var verb in Lexicon.Roots)
                {
                    if (verb.Class == WordClass.Verb && !verb.Transitive && words[1] == verb.Form + ThirdPerson(verb.Form, noun.NounClass))
                    {
                        return EnglishWriter.Write(new Sentence { Subject = new NounPhrase { Noun = noun.English }, Verb = verb.English });
                    }
                }
            }
        }
        throw new NotSupportedException("only the simplest sentences are translated so far");
    }

    // The agreement suffix of a third person singular subject, by noun class. The vowel follows the root's last vowel.
    private static string ThirdPerson(string root, int nounClass)
    {
        bool light = false;
        foreach (char c in root)
        {
            if ("aou".Contains(c))
            {
                light = false;
            }
            else if ("ei".Contains(c))
            {
                light = true;
            }
        }
        return nounClass switch
        {
            1 => light ? "es" : "os",
            2 => light ? "ir" : "ur",
            3 => light ? "et" : "at",
            _ => light ? "iv" : "uv",
        };
    }
}
