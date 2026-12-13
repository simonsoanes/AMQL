namespace Ormesh;

public enum Person { First, Second, Inclusive, Third }
public enum Number { Singular, Dual, Plural }
public enum Tense { Present, Past, Future }
public enum Evidential { Direct, Reported, Inferred }

/// <summary>
/// A noun phrase of the English subset (docs/ENGLISH-SUBSET.md). Either a pronoun (IsPronoun, with
/// Person and Number; Person.First with Dual or Plural is the exclusive "we", Person.Inclusive the
/// inclusive one) or a noun with its modifiers.
/// </summary>
public sealed class NounPhrase
{
    public bool IsPronoun;
    public Person Person = Person.Third;
    public Number Number = Number.Singular;       // nouns: Dual for "two", Plural for a plural noun or a numeral
    public string Noun = "";                      // English singular, as in the lexicon
    public int Numeral;                           // 0 when there is none, else 3 to 215 (and Number is Plural)
    public List<string> Adjectives = new();       // English, in the order written
    public NounPhrase? Possessor;                 // a pronoun or a noun phrase
    public RelativeClause? Relative;
}

/// <summary>"that saw the dog" (HeadIsSubject, Other is the object) or "that the woman saw" (Other is the subject).</summary>
public sealed class RelativeClause
{
    public bool HeadIsSubject;
    public string Verb = "";                      // English base form
    public Tense Tense;
    public bool Negative;
    public NounPhrase? Other;                     // null for an intransitive verb
}

public sealed class Sentence
{
    public NounPhrase Subject = new();
    public string Verb = "";                      // English base form
    public NounPhrase? Object;                    // null for an intransitive verb
    public Tense Tense;
    public bool Negative;
    public Evidential Evidential;
    public bool Question;
}
