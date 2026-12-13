namespace Ormesh;

public enum WordClass { Noun, Verb, Adjective, Numeral }

/// <summary>
/// One root of Ormesh. Form is the underlying (citation) form: the rules of docs/GRAMMAR.md
/// turn it into what is written. The optional stems are the irregular forms of the root.
/// </summary>
public sealed class Root
{
    public string English = "";          // noun: singular; verb: base form; adjective; numeral: digits
    public string Form = "";             // underlying form of the root
    public WordClass Class;
    public int NounClass;                // nouns: 1 to 4 (I to IV)
    public bool Transitive;              // verbs: takes an object
    public bool NoLenition;              // the root's final stop is never lenited (GRAMMAR 4, rule 3)
    public string? PluralStem;           // nouns: suppletive plural stem (takes no plural suffix)
    public string? DualStem;             // nouns: suppletive dual stem (takes no dual suffix)
    public string? PastStem;             // verbs: suppletive stem used in the past tense
    public string? NegativeStem;         // verbs: suppletive stem used under negation
    public string? ClassOneStem;         // adjectives: suppletive stem used with class I nouns
    public string EnglishPlural = "";    // nouns
    public string EnglishThird = "";     // verbs: third person singular present
    public string EnglishPast = "";      // verbs: simple past
    public int Value;                    // numeral roots: 1 to 5, 6, 36
}

public static class Lexicon
{
    public static readonly IReadOnlyList<Root> Roots = Build();

    public static Root? FindEnglish(WordClass wordClass, string english)
    {
        foreach (var root in Roots)
        {
            if (root.Class == wordClass && root.English == english)
            {
                return root;
            }
        }
        return null;
    }

    private static List<Root> Build()
    {
        var list = new List<Root>();
        void Noun(string english, string plural, string form, int nounClass, bool noLenition = false, string? pluralStem = null, string? dualStem = null) =>
            list.Add(new Root { English = english, EnglishPlural = plural, Form = form, Class = WordClass.Noun, NounClass = nounClass, NoLenition = noLenition, PluralStem = pluralStem, DualStem = dualStem });
        void Verb(string english, string third, string past, string form, bool transitive, bool noLenition = false, string? pastStem = null, string? negativeStem = null) =>
            list.Add(new Root { English = english, EnglishThird = third, EnglishPast = past, Form = form, Class = WordClass.Verb, Transitive = transitive, NoLenition = noLenition, PastStem = pastStem, NegativeStem = negativeStem });
        void Adjective(string english, string form, bool noLenition = false, string? classOneStem = null) =>
            list.Add(new Root { English = english, Form = form, Class = WordClass.Adjective, NoLenition = noLenition, ClassOneStem = classOneStem });
        void Numeral(int value, string form) =>
            list.Add(new Root { English = value.ToString(), Form = form, Class = WordClass.Numeral, Value = value });

        // Class I
        Noun("woman", "women", "selit", 1);
        Noun("man", "men", "bargo", 1);
        Noun("child", "children", "nyk", 1);
        Noun("mother", "mothers", "emed", 1);
        Noun("father", "fathers", "toruk", 1);
        Noun("hunter", "hunters", "zhivan", 1);
        Noun("king", "kings", "akhy", 1);
        Noun("friend", "friends", "lin", 1);
        Noun("person", "people", "dhum", 1, pluralStem: "kelv");
        Noun("enemy", "enemies", "gozh", 1);
        Noun("sun", "suns", "ire", 1);
        // Class II
        Noun("dog", "dogs", "rekh", 2);
        Noun("horse", "horses", "pulat", 2);
        Noun("bird", "birds", "chiv", 2);
        Noun("fish", "fishes", "mezeg", 2);
        Noun("wolf", "wolves", "urg", 2);
        Noun("snake", "snakes", "sithe", 2);
        Noun("bear", "bears", "obak", 2);
        Noun("cat", "cats", "nup", 2, noLenition: true);
        Noun("moon", "moons", "ajo", 2);
        // Class III
        Noun("house", "houses", "tab", 3);
        Noun("knife", "knives", "kes", 3);
        Noun("stone", "stones", "gat", 3);
        Noun("boat", "boats", "ludh", 3);
        Noun("door", "doors", "evik", 3);
        Noun("tree", "trees", "zot", 3, pluralStem: "zend");
        Noun("road", "roads", "aro", 3);
        Noun("pot", "pots", "thuk", 3, noLenition: true);
        Noun("spear", "spears", "jekh", 3);
        Noun("hand", "hands", "pam", 3, dualStem: "pavu");
        // Class IV
        Noun("water", "waters", "ghal", 4);
        Noun("fire", "fires", "pesh", 4);
        Noun("river", "rivers", "viri", 4);
        Noun("song", "songs", "lejo", 4);
        Noun("wind", "winds", "shuf", 4);
        Noun("meat", "meats", "dreb", 4);
        Noun("name", "names", "iz", 4);
        Noun("night", "nights", "mokt", 4);
        Noun("honey", "honeys", "syl", 4);
        Noun("dream", "dreams", "neve", 4);

        // Transitive verbs
        Verb("see", "sees", "saw", "zev", true);
        Verb("hear", "hears", "heard", "kun", true);
        Verb("eat", "eats", "ate", "mat", true, pastStem: "nogh");
        Verb("know", "knows", "knew", "ogil", true, negativeStem: "thab");
        Verb("take", "takes", "took", "rep", true);
        Verb("kill", "kills", "killed", "dykh", true);
        Verb("love", "loves", "loved", "seni", true);
        Verb("follow", "follows", "followed", "arg", true);
        Verb("find", "finds", "found", "wele", true);
        Verb("call", "calls", "called", "ishu", true);
        Verb("carry", "carries", "carried", "bot", true, noLenition: true);
        Verb("bite", "bites", "bit", "chak", true);
        Verb("fear", "fears", "feared", "jid", true);
        Verb("make", "makes", "made", "pury", true);
        Verb("break", "breaks", "broke", "tezh", true);
        // Intransitive verbs
        Verb("go", "goes", "went", "ol", false, pastStem: "vesh", negativeStem: "um");
        Verb("come", "comes", "came", "ine", false, pastStem: "dak");
        Verb("sleep", "sleeps", "slept", "sut", false);
        Verb("run", "runs", "ran", "gelt", false);
        Verb("sing", "sings", "sang", "lir", false);
        Verb("die", "dies", "died", "khom", false);
        Verb("fall", "falls", "fell", "upe", false);
        Verb("laugh", "laughs", "laughed", "zik", false);
        Verb("wait", "waits", "waited", "eb", false);
        Verb("swim", "swims", "swam", "ghyz", false);

        Adjective("old", "mor");
        Adjective("young", "desh");
        Adjective("big", "gur", classOneStem: "akra");
        Adjective("small", "rit");
        Adjective("black", "nyth");
        Adjective("white", "elu");
        Adjective("red", "kez");
        Adjective("good", "sib");
        Adjective("bad", "vop", noLenition: true);
        Adjective("strong", "takh");
        Adjective("fast", "ile");
        Adjective("wet", "zhup");
        Adjective("wise", "jith");
        Adjective("hungry", "mek");

        Numeral(1, "lu");
        Numeral(2, "zhak");
        Numeral(3, "mev");
        Numeral(4, "ob");
        Numeral(5, "dhin");
        Numeral(6, "gash");
        Numeral(36, "ruk");
        return list;
    }
}
