namespace Ormesh;

/// <summary>Reads a sentence of the English subset (docs/ENGLISH-SUBSET.md). Throws FormatException on anything else.</summary>
public sealed class EnglishParser
{
    private readonly List<string> _tokens;
    private int _position;

    private EnglishParser(List<string> tokens) => _tokens = tokens;

    public static Sentence Parse(string text)
    {
        text = text.Trim();
        if (text.Length < 2)
        {
            throw new FormatException("empty sentence");
        }
        var sentence = new Sentence();
        char end = text[^1];
        if (end == '?')
        {
            sentence.Question = true;
        }
        else if (end != '.')
        {
            throw new FormatException("a sentence ends in '.' or '?'");
        }
        text = text[..^1];
        if (text.EndsWith(", reportedly", StringComparison.Ordinal))
        {
            sentence.Evidential = Evidential.Reported;
            text = text[..^", reportedly".Length];
        }
        else if (text.EndsWith(", apparently", StringComparison.Ordinal))
        {
            sentence.Evidential = Evidential.Inferred;
            text = text[..^", apparently".Length];
        }
        var tokens = text.Split(' ', StringSplitOptions.RemoveEmptyEntries).ToList();
        if (tokens.Count == 0)
        {
            throw new FormatException("empty sentence");
        }
        if (tokens[0] != "I")
        {
            if (!char.IsUpper(tokens[0][0]))
            {
                throw new FormatException("a sentence starts with a capital letter");
            }
            tokens[0] = char.ToLowerInvariant(tokens[0][0]) + tokens[0][1..];
        }
        var parser = new EnglishParser(tokens);
        if (sentence.Question)
        {
            parser.ParseQuestion(sentence);
        }
        else
        {
            parser.ParseStatement(sentence);
        }
        if (parser._position != tokens.Count)
        {
            throw new FormatException("unexpected '" + tokens[parser._position] + "'");
        }
        return sentence;
    }

    private string? Peek => _position < _tokens.Count ? _tokens[_position] : null;

    private string Next() => _position < _tokens.Count ? _tokens[_position++] : throw new FormatException("the sentence ends too soon");

    private void Expect(string token)
    {
        string found = Next();
        if (found != token)
        {
            throw new FormatException("expected '" + token + "', found '" + found + "'");
        }
    }

    private void ParseStatement(Sentence sentence)
    {
        sentence.Subject = ParseNounPhrase(subject: true);
        var (verb, tense, negative) = ParseVerbGroup(IsThirdSingular(sentence.Subject));
        sentence.Verb = verb.English;
        sentence.Tense = tense;
        sentence.Negative = negative;
        if (verb.Transitive)
        {
            sentence.Object = ParseNounPhrase(subject: false);
        }
    }

    private void ParseQuestion(Sentence sentence)
    {
        string auxiliary = Next();
        sentence.Subject = ParseNounPhrase(subject: true);
        bool third = IsThirdSingular(sentence.Subject);
        switch (auxiliary)
        {
            case "did": sentence.Tense = Tense.Past; break;
            case "will": sentence.Tense = Tense.Future; break;
            case "does" when third: sentence.Tense = Tense.Present; break;
            case "do" when !third: sentence.Tense = Tense.Present; break;
            default: throw new FormatException("a question cannot start with '" + auxiliary + "' here");
        }
        if (Peek == "not")
        {
            _position++;
            sentence.Negative = true;
        }
        var verb = BaseVerb(Next());
        sentence.Verb = verb.English;
        if (verb.Transitive)
        {
            sentence.Object = ParseNounPhrase(subject: false);
        }
    }

    public static bool IsThirdSingular(NounPhrase phrase) => !phrase.IsPronoun && phrase.Number == Number.Singular;

    private static Root BaseVerb(string token) =>
        Lexicon.FindEnglish(WordClass.Verb, token) ?? throw new FormatException("unknown verb '" + token + "'");

    private (Root Verb, Tense Tense, bool Negative) ParseVerbGroup(bool thirdSingular)
    {
        string token = Next();
        switch (token)
        {
            case "did":
                Expect("not");
                return (BaseVerb(Next()), Tense.Past, true);
            case "does" when thirdSingular:
            case "do" when !thirdSingular:
                Expect("not");
                return (BaseVerb(Next()), Tense.Present, true);
            case "will":
                bool negative = Peek == "not";
                if (negative)
                {
                    _position++;
                }
                return (BaseVerb(Next()), Tense.Future, negative);
        }
        foreach (var root in Lexicon.Roots)
        {
            if (root.Class != WordClass.Verb)
            {
                continue;
            }
            if (root.EnglishPast == token)
            {
                return (root, Tense.Past, false);
            }
            if ((thirdSingular ? root.EnglishThird : root.English) == token)
            {
                return (root, Tense.Present, false);
            }
        }
        throw new FormatException("'" + token + "' is not a verb form that fits here");
    }

    private (Person Person, Number Number) ParseTag(bool first)
    {
        string tag = Next();
        if (!tag.StartsWith('('))
        {
            throw new FormatException("expected a tag in brackets after the pronoun");
        }
        if (!tag.EndsWith(')'))
        {
            tag += " " + Next();
        }
        if (first)
        {
            switch (tag)
            {
                case "(inclusive)": return (Person.Inclusive, Number.Plural);
                case "(exclusive)": return (Person.First, Number.Plural);
                case "(dual inclusive)": return (Person.Inclusive, Number.Dual);
                case "(dual exclusive)": return (Person.First, Number.Dual);
            }
        }
        else
        {
            switch (tag)
            {
                case "(singular)": return (Person.Second, Number.Singular);
                case "(dual)": return (Person.Second, Number.Dual);
                case "(plural)": return (Person.Second, Number.Plural);
            }
        }
        throw new FormatException("unknown tag " + tag);
    }

    private NounPhrase? TryPronoun(string singular, string plural, string second)
    {
        string? token = Peek;
        if (token is null || (token != singular && token != plural && token != second))
        {
            return null;
        }
        _position++;
        var pronoun = new NounPhrase { IsPronoun = true, Person = Person.First, Number = Number.Singular };
        if (token != singular)
        {
            (pronoun.Person, pronoun.Number) = ParseTag(first: token == plural);
        }
        return pronoun;
    }

    private bool StartsNounPhrase()
    {
        string? token = Peek;
        return token is "the" or "my" or "your" or "our" or "I" or "you" or "we";
    }

    private NounPhrase ParseNounPhrase(bool subject)
    {
        var pronoun = subject ? TryPronoun("I", "we", "you") : TryPronoun("me", "us", "you");
        if (pronoun is not null)
        {
            return pronoun;
        }
        NounPhrase? possessor = TryPronoun("my", "our", "your");
        if (possessor is null)
        {
            Expect("the");
        }
        while (true)
        {
            var phrase = new NounPhrase { Possessor = possessor };
            string token = Next();
            bool quantified = false;
            if (token == "two")
            {
                phrase.Number = Number.Dual;
                quantified = true;
                token = Next();
            }
            else if (char.IsDigit(token[0]))
            {
                if (!int.TryParse(token, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int value)
                    || value < 3 || value > 215 || token[0] == '0')
                {
                    throw new FormatException("a numeral is 3 to 215");
                }
                phrase.Numeral = value;
                phrase.Number = Number.Plural;
                quantified = true;
                token = Next();
            }
            while (Lexicon.FindEnglish(WordClass.Adjective, token) is not null)
            {
                phrase.Adjectives.Add(token);
                token = Next();
            }
            bool possessive = false;
            if (token.EndsWith("'s", StringComparison.Ordinal))
            {
                possessive = true;
                token = token[..^2];
            }
            else if (token.EndsWith("s'", StringComparison.Ordinal))
            {
                possessive = true;
                token = token[..^1];
            }
            Root? noun = null;
            bool plural = false;
            foreach (var root in Lexicon.Roots)
            {
                if (root.Class == WordClass.Noun && (root.English == token || root.EnglishPlural == token))
                {
                    noun = root;
                    plural = root.EnglishPlural == token;
                }
            }
            if (noun is null)
            {
                throw new FormatException("unknown noun '" + token + "'");
            }
            if (quantified && !plural)
            {
                throw new FormatException("a counted noun is plural");
            }
            if (plural && !quantified)
            {
                phrase.Number = Number.Plural;
            }
            phrase.Noun = noun.English;
            if (possessive)
            {
                possessor = phrase;
                continue;
            }
            if (Peek == "that")
            {
                _position++;
                phrase.Relative = ParseRelative(phrase);
            }
            return phrase;
        }
    }

    private RelativeClause ParseRelative(NounPhrase head)
    {
        var clause = new RelativeClause();
        Root verb;
        if (StartsNounPhrase())
        {
            clause.Other = ParseNounPhrase(subject: true);
            (verb, clause.Tense, clause.Negative) = ParseVerbGroup(IsThirdSingular(clause.Other));
            if (!verb.Transitive)
            {
                throw new FormatException("'" + verb.English + "' takes no object");
            }
        }
        else
        {
            clause.HeadIsSubject = true;
            (verb, clause.Tense, clause.Negative) = ParseVerbGroup(IsThirdSingular(head));
            if (verb.Transitive)
            {
                clause.Other = ParseNounPhrase(subject: false);
            }
        }
        clause.Verb = verb.English;
        return clause;
    }
}
