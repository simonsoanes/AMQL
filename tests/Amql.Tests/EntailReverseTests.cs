using System.Text.RegularExpressions;
using Amql.Entail;
using Xunit;

namespace Amql.Tests;

/// <summary>scripts/entail/reverse.entail.txt: a string kept as a stack of characters and written
/// backwards. With no partner the program spells the single characters alone, so the texts here
/// are cut into characters, but for the words the program names.</summary>
public partial class EntailReverseTests
{
    private static readonly Lazy<EntailProgram> Reverse = new(() =>
        // SAY = 1: with no model beside it the program says its answer outright.
        EntailCompiler.Compile(EntailConstants.Set(
            File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "reverse.entail.txt")), "SAY=1")));

    /// <summary>Outside quotation marks the words the program names are tokens, with the blank
    /// before them; everything else, and all that is quoted, is cut into characters. A chat
    /// template's marks, and the role after the one that opens a turn, are tokens wherever they stand.</summary>
    private static List<string> Cut(string text)
    {
        var tokens = new List<string>();
        char quoted = '\0';
        for (int i = 0; i < text.Length;)
        {
            var mark = Mark().Match(text, i);
            if (mark.Success && mark.Index == i)
            {
                tokens.Add(mark.Value);
                i += mark.Length;
                quoted = '\0';
                continue;
            }
            var m = quoted == '\0' ? Word().Match(text, i) : Match.Empty;
            if (m.Success && m.Index == i)
            {
                tokens.Add(m.Value);
                i += m.Length;
                continue;
            }
            char c = text[i++];
            tokens.Add(c.ToString());
            if (c is '"' or '\'' or '`')
            {
                quoted = quoted == c ? '\0' : quoted == '\0' ? c : quoted;
            }
        }
        return tokens;
    }

    [GeneratedRegex(@"\G ?(?:backwards|backward|reversed|reverse|Reverse|Spell|spell|words|word|string|the|this|it|following|of|in|is|order|What|Write|written|spelled|characters|function|Python|list)(?![A-Za-z])")]
    private static partial Regex Word();

    [GeneratedRegex(@"\G(?:<\|im_start\|>|<\|im_end\|>|<think>|</think>|(?<=<\|im_start\|>)(?:assistant|user|system))")]
    private static partial Regex Mark();

    private static string Answer(string text) => new EntailStream(Reverse.Value).Answer(Cut(text), limit: 80);

    private static readonly Lazy<EntailProgram> Beside = new(() =>
        EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "reverse.entail.txt"))));

    /// <summary>As written (SAY = 0), beside a model that takes whatever the program prefers: what it would
    /// have the reply go on with after this text, token by token, until it prefers nothing.</summary>
    private static string Offered(string text)
    {
        var p = Beside.Value;
        var stream = new EntailStream(p);
        double[]? row = null;
        foreach (string token in Cut(text))
        {
            row = stream.Step(token);
        }
        var offered = new System.Text.StringBuilder();
        for (int i = 0; i < 80 && row is not null; i++)
        {
            if (EntailInterpreter.Output(p, row, proposals: true) is not { Length: > 0 } next)
            {
                break;
            }
            offered.Append(next);
            row = stream.Step(next);
        }
        return offered.ToString();
    }

    private const string User = "<|im_start|>user\n", Reply = "<|im_end|>\n<|im_start|>assistant\n<think></think>", End = "<|im_end|>\n";

    [Theory]
    [InlineData("Write the string \"igjqhyskirne\" backwards.", "enriksyhqjgi")]
    [InlineData("What is the word \"silhouette\" spelled backwards?", "etteuohlis")]
    [InlineData("What is 'abeuldmorbuau' reversed?", "uaubromdlueba")]
    [InlineData("Write `pFqaDZeV7G5If` in reverse order, character by character.", "fI5G7VeZDaqFp")]
    [InlineData("Reverse the string \"Entropy is not disorder\" character by character.", "redrosid ton si yportnE")]   // blanks are characters
    [InlineData("Write the string \"abc-def_ghi.jk, lm!\" backwards.", "!ml ,kj.ihg_fed-cba")]                        // and so is punctuation
    [InlineData("Spell strawberry backwards.", "yrrebwarts")]                                                          // the word before `backwards`
    [InlineData("What is lemon reversed?", "nomel")]
    [InlineData("What is the word rhythm spelled backwards?", "mhtyhr")]                                               // a small word between
    [InlineData("Reverse the word archaeology.", "ygoloeahcra")]                                                       // the word after `word`
    [InlineData("Reverse this string: w5DQL05HA064G\n", "G460AH50LQD5w")]                                              // and after a colon
    [InlineData("Write the string \"first\" backwards, not \"second\".", "tsrif")]                                     // the first quoted string is the one
    public void WritesAStringBackwards(string text, string answer) => Assert.Equal(answer, Answer(text));

    [Theory]
    [InlineData("Reverse the order of the words in \"hello big world\".")]       // words, not characters
    [InlineData("Write a Python function that reverses \"hello\".")]             // a program is wanted
    [InlineData("Reverse the list [1, 2, 3].")]
    [InlineData("The file is called \"report.txt\".")]                           // nothing asks for a reversal
    [InlineData("Write it backwards.")]                                          // no string
    [InlineData("What does the word \"reverse\" mean?")]                         // the word is quoted, not asked for
    [InlineData("Write the string \"a\" backwards.")]                            // one character
    public void SaysNothingWhenUnsure(string text) => Assert.Equal("", Answer(text));

    /// <summary>A conversation of several turns, beside a model: a string and its request last for the turn
    /// they are asked in and the reply to it, and no longer.</summary>
    [Theory]
    [InlineData(User + "Spell strawberry backwards." + Reply, "yrrebwarts")]
    // a later reply is not reversed
    [InlineData(User + "Spell strawberry backwards." + Reply + "yrrebwarts" + End + User + "What is the capital of France?" + Reply, "")]
    [InlineData(User + "Write the string \"igjqhyskirne\" backwards." + Reply + "enriksyhqjgi" + End + User + "Thanks. Now tell me a short joke." + Reply, "")]
    [InlineData(User + "Spell strawberry backwards." + Reply + "yrrebwarts" + End + User + "Thanks." + Reply + "You are welcome." + End + User + "And the capital of Spain?" + Reply, "")]
    // a second reversal is of the new string, not the old one
    [InlineData(User + "Spell strawberry backwards." + Reply + "yrrebwarts" + End + User + "Now reverse the word \"silhouette\"." + Reply, "etteuohlis")]
    [InlineData(User + "Write the string \"igjqhyskirne\" backwards." + Reply + "enriksyhqjgi" + End + User + "What is lemon reversed?" + Reply, "nomel")]
    // a word that is quoted, with no request, is not reversed (nor is the one before it)
    [InlineData(User + "Spell strawberry backwards." + Reply + "yrrebwarts" + End + User + "The file is called \"report.txt\". What kind of file is it?" + Reply, "")]
    [InlineData(User + "Spell strawberry backwards." + Reply + "yrrebwarts" + End + User + "What does \"strawberry\" mean?" + Reply, "")]
    // once the reply has said the answer it is not offered again in that reply
    [InlineData(User + "Spell strawberry backwards." + Reply + "yrrebwarts\n", "")]
    [InlineData(User + "Spell strawberry backwards." + Reply + "yrrebwarts.\n", "")]
    // but an answer found while thinking is still to be said in the reply
    [InlineData(User + "Spell strawberry backwards." + End + "<|im_start|>assistant\n<think>\nLetter by letter:\nyrrebwarts\nDone.\n</think>", "yrrebwarts")]
    // a conversation written out in one message: the answer given there has been given
    [InlineData(User + "Q: Spell strawberry backwards.\nA:\nyrrebwarts\nQ: What is the capital of France?" + Reply, "")]
    [InlineData(User + "Q: Write the string \"igjqhyskirne\" backwards.\nA: \"enriksyhqjgi\"\nQ: Tell me a joke." + Reply, "")]
    [InlineData(User + "Q: Write the string \"abc\" backwards.\nA: \"cba\"\nQ: Write the string \"hello\" backwards." + Reply, "olleh")]
    public void AnswersOnlyTheTurnThatAsks(string text, string offered) => Assert.Equal(offered, Offered(text));

    /// <summary>The same with no model beside it (SAY = 1), where the program speaks after the end of a sentence.</summary>
    [Theory]
    [InlineData("<|im_start|>user\nSpell strawberry backwards.<|im_end|>\n<|im_start|>assistant\nyrrebwarts<|im_end|>\n<|im_start|>user\nWhat is the capital of France?", "")]
    [InlineData("<|im_start|>user\nSpell strawberry backwards.<|im_end|>\n<|im_start|>assistant\nyrrebwarts<|im_end|>\n<|im_start|>user\nReverse the word \"silhouette\".", "etteuohlis")]
    [InlineData("<|im_start|>user\nSpell strawberry backwards.<|im_end|>\n<|im_start|>assistant\nyrrebwarts<|im_end|>\n<|im_start|>user\nThe file is called \"report.txt\".", "")]
    [InlineData("<|im_start|>user\nSpell strawberry backwards.<|im_end|>\n<|im_start|>assistant\nyrrebwarts.", "")]              // said already
    [InlineData("Write the string \"abc\" backwards.\ncba\nWhat is the capital of France?", "")]                              // answered in the text
    [InlineData("Write the string \"abc\" backwards.\ncba\nWrite the string \"hello\" backwards.", "olleh")]               // and asked again
    public void AnswersOnlyTheTurnThatAsksAlone(string text, string answer) => Assert.Equal(answer, Answer(text));

    [Fact]
    public void GivesUpPastItsLength()
    {
        string s = string.Concat(Enumerable.Range(0, 64).Select(i => (char)('a' + i % 26)));
        Assert.Equal(new string([.. s.Reverse()]), Answer($"Write the string \"{s}\" backwards."));
        Assert.Equal("", Answer($"Write the string \"{s}x\" backwards."));
    }

    /// <summary>As written, the program forces nothing: every token is a preference the host weighs
    /// against its own model.</summary>
    [Fact]
    public void PrefersItsAnswerBesideAModel()
    {
        var p = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "reverse.entail.txt")));
        Assert.Empty(p.Emits);
        Assert.NotEmpty(p.Prefers);
    }

    [Fact]
    public void AgreesWithReversal()
    {
        var random = new Random(20261218);
        const string letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.,!? ";
        string[] ask = ["Write the string \"{0}\" backwards.", "What is '{0}' reversed?", "Reverse the string `{0}`.", "Write \"{0}\" in reverse order."];
        for (int trial = 0; trial < 120; trial++)
        {
            int length = 2 + random.Next(trial % 3 == 0 ? 62 : 20);
            string s = string.Concat(Enumerable.Range(0, length).Select(_ => letters[random.Next(trial % 2 == 0 ? 26 : letters.Length)])).Trim();
            if (s.Length < 2)
            {
                continue;
            }
            Assert.Equal(new string([.. s.Reverse()]), Answer(string.Format(ask[trial % ask.Length], s)));
        }
    }
}
