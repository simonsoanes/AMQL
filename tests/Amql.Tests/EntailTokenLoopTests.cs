using System.Text.Json.Nodes;
using Amql.Entail;
using Xunit;

namespace Amql.Tests;

/// <summary><c>for token … matching</c>, <c>only/forbid matching</c>, <c>for</c> items in a <c>when</c>
/// list and the text functions: a program names the shape of the tokens it reads, and the compiler
/// finds them in the vocabulary of the model it is built for.</summary>
public class EntailTokenLoopTests
{
    private static readonly EntailVocabulary Vocab = EntailVocabulary.Of(["((", ")]", " (", "))))))", "xAB", "xab", "ABC", " hello", "Ab"]);

    private static Dictionary<string, double> Writes(EntailProgram p, string token) =>
        p.Tokens[token].ToDictionary(w => p.Lanes[w.Key].Name, w => w.Value);

    [Fact]
    public void A_Token_Loop_Runs_Over_The_Tokens_The_Pattern_Matches_With_Their_Groups()
    {
        var p = EntailCompiler.Compile("""
            const K = 5
            state n, open, kind[K + 1], blank
            for token T matching "( ?)([()\[\]]{1,{K}})"
                token "{T}" means n = len(T_2), open = find("([", T_2, 0)
                if len(T_1)
                    token "{T}" means blank = 1
                end
                for j in 1 to len(T_2)
                    token "{T}" means kind[j] = find("()[]", T_2, j - 1)
                end
            end
            """, vocabulary: Vocab);

        // the single characters are always there; "))))))" is one bracket too many
        Assert.Equal(["(", ")", "[", "]", " (", "((", ")]"], p.Tokens.Keys);
        Assert.Equal(new Dictionary<string, double> { ["n"] = 2, ["open"] = 0, ["kind[1]"] = 2, ["kind[2]"] = 4 }, Writes(p, ")]"));
        Assert.Equal(new Dictionary<string, double> { ["n"] = 1, ["open"] = 1, ["blank"] = 1, ["kind[1]"] = 1 }, Writes(p, " ("));
    }

    [Fact]
    public void Longest_First_And_The_Index_Give_The_Order_Of_The_Tokens()
    {
        var p = EntailCompiler.Compile("""
            state at[count("x?[A-Fa-f]{2,3}")]
            for token T matching "x?[A-Fa-f]{2,3}" longest first at I
                token "{T}" means at[I] = I + 1
            end
            """, vocabulary: Vocab);
        // longest first, and by character code among tokens of one length
        Assert.Equal(["ABC", "xAB", "xab", "Ab"], p.Tokens.Keys);
        Assert.Equal(4, Writes(p, "Ab")["at[3]"]);
    }

    [Fact]
    public void A_Mask_May_Name_Its_Tokens_By_Pattern()
    {
        var p = EntailCompiler.Compile("""
            state a, b
            token "x" means a = 1
            entail b when a
            forbid matching "[A-Z][A-Za-z]*", "\)+" when b
            """, vocabulary: Vocab);
        var (allow, texts, _) = Assert.Single(p.Masks);
        Assert.False(allow);
        var capitals = Enumerable.Range('A', 26).Select(c => ((char)c).ToString());
        Assert.Equal([.. capitals, "Ab", "ABC", ")", "))))))"], texts);
    }

    [Fact]
    public void A_For_Item_In_A_When_List_Is_One_Item_For_Each_Value()
    {
        const string Head = "state a[4], b\ntoken \"x\" means a[0] = 1\n";
        var looped = EntailCompiler.Compile(Head + "entail b when a[3], for j in 0 to 2: a[j], not a[1]\n");
        var written = EntailCompiler.Compile(Head + "entail b when a[3], a[0], a[1], a[2], not a[1]\n");
        Assert.Equal(written.Ops.Count, looped.Ops.Count);
        for (int i = 0; i < written.Ops.Count; i++)
        {
            var (w, l) = ((Neuron)written.Ops[i], (Neuron)looped.Ops[i]);
            Assert.Equal(w.Gate.Key(), l.Gate.Key());
            Assert.Equal(w.Up.Key(), l.Up.Key());
        }
    }

    [Fact]
    public void The_Text_Functions_Read_A_Token()
    {
        var p = EntailCompiler.Compile("""
            state v[8]
            const WORD = "hello"
            for token T matching " hello"
                token "{T}" means v[0] = len(T), v[1] = code(T, -1), v[2] = code(T, 0), v[3] = find("lo", T, 3)
                token "{T}" means v[4] = matches(T, " h.*"), v[5] = count("[a-z]"), v[6] = hex("ff"), v[7] = hex("0aF", 2)
            end
            if matches(WORD, "{WORD}")
                token "y" means v[0] = 1
            end
            """, vocabulary: Vocab);
        Assert.Equal(new Dictionary<string, double>
        {
            ["v[0]"] = 6, ["v[1]"] = 'o', ["v[2]"] = ' ', ["v[3]"] = 1, ["v[4]"] = 1, ["v[5]"] = 26, ["v[6]"] = 255, ["v[7]"] = 15,
        }, Writes(p, " hello"));
        Assert.True(p.Tokens.ContainsKey("y"));
    }

    [Fact]
    public void A_Program_With_No_Partner_Runs_Its_Loops_Over_The_Single_Characters()
    {
        var p = EntailCompiler.Compile("state a\nfor token T matching \"[a-c]+\"\n    token \"{T}\" means a = 1\nend\n");
        Assert.Equal(["a", "b", "c"], p.Tokens.Keys);
    }

    [Fact]
    public void A_Byte_Level_Vocabulary_Is_Read_As_Its_Texts()
    {
        using var dir = new TempDir();
        // Ġ a blank, Ċ a new line, Ã© the two bytes of é; Ã alone is half a character and no text
        WriteTokenizer(dir.Path, ["Ġ((", "Ċ", "Ã©", "Ã", "ab"], byteLevel: true);
        var v = EntailVocabulary.FromTokenizer(dir.Path);
        Assert.Equal(["ab", " (("], v.Matching(".*[(b].*").Where(t => t.Length > 1));
        Assert.Contains("\n", v.Matching("\n"));
        Assert.Contains("é", v.Matching("é"));
        Assert.Empty(v.Matching("Ã"));
    }

    [Fact]
    public void A_SentencePiece_Vocabulary_Reads_The_Blank_And_Byte_Fallback_Pieces()
    {
        using var dir = new TempDir();
        WriteTokenizer(dir.Path, ["▁((", "<0x7E>", "<0x00>", "<0xC3>"], byteLevel: false);
        var v = EntailVocabulary.FromTokenizer(dir.Path);
        Assert.Contains(" ((", v.Matching(" \\(\\("));
        Assert.Empty(v.Matching("<0x..>"));
        Assert.Contains("\0", v.Matching("\0"));               // <0x00> is the character it stands for
        Assert.Empty(v.Matching("[^\\x00-\\x7f]+"));          // <0xC3> is half of one, and no text
    }

    private static void WriteTokenizer(string dir, string[] pieces, bool byteLevel)
    {
        var vocab = new JsonObject();
        for (int i = 0; i < pieces.Length; i++)
        {
            vocab[pieces[i]] = i;
        }
        var root = new JsonObject
        {
            ["model"] = new JsonObject { ["type"] = "BPE", ["vocab"] = vocab },
            ["pre_tokenizer"] = byteLevel ? new JsonObject { ["type"] = "ByteLevel" } : new JsonObject { ["type"] = "Metaspace" },
        };
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), root.ToJsonString());
    }
}

/// <summary>A vocabulary for the tests of a program that reads joined tokens: what a test's own
/// cutter makes of every text in its cases, and each text as it is given (a case may list its
/// tokens), as a tokenizer would have them. With none, a program's token loops see only the
/// single characters.</summary>
internal static class EntailTestVocabulary
{
    public static EntailVocabulary Of(Type tests, Func<string, IEnumerable<string>> cut) =>
        EntailVocabulary.Of(tests.GetMethods(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Static)
            .SelectMany(m => System.Reflection.CustomAttributeExtensions.GetCustomAttributes<InlineDataAttribute>(m).SelectMany(a => a.GetData(m)))
            .SelectMany(row => row).OfType<string>()
            .SelectMany(text => cut(text).Append(text)));
}
