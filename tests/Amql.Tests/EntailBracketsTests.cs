using System.Text.RegularExpressions;
using Amql.Entail;
using Xunit;

namespace Amql.Tests;

/// <summary>scripts/entail/brackets.entail.txt: a string of brackets read by a stack machine, and
/// whether it is balanced, how deep it nests and what would close it.</summary>
public partial class EntailBracketsTests
{
    private static readonly Lazy<EntailProgram> Brackets = new(() =>
        // SAY = 1: with no model beside it the program says its answer outright.
        // Its bracket tokens are those the tests cut their texts into, and those a case lists.
        EntailCompiler.Compile(EntailConstants.Set(
            File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "brackets.entail.txt")), "SAY=1"),
            vocabulary: EntailTestVocabulary.Of(typeof(EntailBracketsTests), Cut)));

    /// <summary>A word takes the blank before it, and anything else stands alone: a bracket a token.</summary>
    private static List<string> Cut(string text) => [.. Pieces().Matches(text).Select(m => m.Value)];

    [GeneratedRegex(@" ?[A-Za-z]+|.", RegexOptions.Singleline)]
    private static partial Regex Pieces();

    private static string Answer(string text) => new EntailStream(Brackets.Value).Answer(Cut(text), limit: 20);

    [Theory]
    [InlineData("Is this bracket string correctly balanced and nested? ([{}])[()]\nAnswer yes or no.", "Yes")]
    [InlineData("Is this bracket string correctly balanced and nested? ([{}])[(])\nAnswer yes or no.", "No")]   // crossed
    [InlineData("Are the brackets in [{([[([(())][])]])}] balanced?", "Yes")]
    [InlineData("Are the brackets in [{([[([(())][])]])}]] balanced?", "No")]                                    // one too many
    [InlineData("Is `(()(` a valid bracket sequence?", "No")]                                                    // left open
    [InlineData("Is )()( balanced?", "No")]                                                                      // closed before it opened
    [InlineData("Is ((())) balanced or not?", "Yes")]
    [InlineData("Check whether the following brackets are properly matched: ( ( [ ] ) { } )\n", "Yes")]          // blanks between them
    [InlineData("What is the maximum nesting depth of {[()()]}[]?", "3")]
    [InlineData("What is the maximum nesting depth of ((((((((((((()))))))))))))?", "13")]
    [InlineData("How deeply nested is this at its deepest point? ()()()()\n", "1")]
    [InlineData("Which closing brackets must be appended to {[(()[ to balance it?", "])]}")]
    [InlineData("Complete this bracket sequence so that every bracket is closed: {}[(((){}\nGive only the characters to append.", "))]")]
    [InlineData("Is `(()` a valid bracket sequence?", "No")]                                                     // three brackets are a string
    [InlineData("Complete this so every bracket is closed. Reply with only the closing brackets: (a[b{c\n", "}])")] // letters among them
    [InlineData("Which closing brackets must be appended to f(x[i]{key to balance it?", "})")]
    [InlineData("Which closing brackets must be appended to k[g{key to balance it?", "}]")]                    // two, with letters
    [InlineData("Which closing bracket(s) must be appended to {[(()[ to balance it?", "])]}")]                  // `(s)` in the words is no string
    public void ReadsAStringOfBrackets(string text, string answer) => Assert.Equal(answer, Answer(text));

    [Theory]
    [InlineData("Is `()` a valid bracket sequence?")]                                     // two brackets are not taken for a string
    [InlineData("Close every bracket in f(x) + g(y[i, j]) + h({k: 1}). Reply with the closing brackets.")]    // code that blanks cut
    [InlineData("Is ((())) unbalanced?")]                                                 // the sense turned round
    [InlineData("Are ((())) and (()))( balanced?")]                                       // two strings
    [InlineData("What is the maximum nesting depth of {[()()]}[?")]                       // no depth of a string that is not balanced
    [InlineData("Which closing brackets must be appended to {[(()[]}) to balance it?")]   // nothing closes a string that is already wrong
    [InlineData("Which closing brackets must be appended to {[()]} to balance it?")]      // or one that is closed
    [InlineData("The call foo(bar(1), [2, 3]) is fine. Is it balanced?")]                 // code is not a string of brackets
    [InlineData("The string (()()) has six characters.")]                                 // nothing asked
    public void SaysNothingWhenUnsure(string text) => Assert.Equal("", Answer(text));

    /// <summary>A tokenizer joins brackets, and ends a sentence in the same token as the last one.</summary>
    [Theory]
    [InlineData("Yes", " Is", " ((", "({", "}", "))", ")", " balanced", "?")]
    [InlineData("No", " Is", " ((", "({", "]", "))", ")", " balanced", "?")]
    [InlineData("4", " The", " depth", " of", " (((", "()", "[]", ")))", " is", "?")]
    [InlineData(")))", " Which", " closing", " brackets", " complete", " ((", "({", "}", ".", "\n")]   // `}` and the full stop apart
    [InlineData("}])", " Reply", " with", " the", " closing", " brackets", ":", " ", "(a", "[b", "{", "c", "\n")] // letters in the bracket's token
    public void ReadsJoinedBrackets(string answer, params string[] tokens) =>
        Assert.Equal(answer, new EntailStream(Brackets.Value).Answer([.. tokens], limit: 20));

    /// <summary>As written, the program forces nothing: every token is a preference the host weighs
    /// against its own model.</summary>
    [Fact]
    public void PrefersItsAnswerBesideAModel()
    {
        var p = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "brackets.entail.txt")));
        Assert.Empty(p.Emits);
        Assert.NotEmpty(p.Prefers);
    }

    /// <summary>Random strings, whole and damaged, against a stack kept in the ordinary way.</summary>
    [Fact]
    public void AgreesWithAStack()
    {
        var random = new Random(20261218);
        const string open = "([{", close = ")]}";
        for (int trial = 0; trial < 150; trial++)
        {
            var text = new List<char>();
            var pending = new Stack<char>();
            int left = 2 + random.Next(30);
            while (left > 0 || pending.Count > 0)
            {
                if (pending.Count > 0 && (left == 0 || random.Next(2) == 0))
                {
                    text.Add(pending.Pop());
                }
                else
                {
                    int kind = random.Next(3);
                    text.Add(open[kind]);
                    pending.Push(close[kind]);
                    left--;
                }
            }
            switch (trial % 4)
            {
                case 1: text[random.Next(text.Count)] = "([{)]}"[random.Next(6)]; break;
                case 2: text.RemoveAt(random.Next(text.Count)); break;
                case 3: text.RemoveRange(1 + random.Next(text.Count - 1), 0); text = text[..(1 + random.Next(text.Count))]; break;
            }
            bool wrong = false;
            int deepest = 0;
            var stack = new Stack<char>();
            foreach (char c in text)
            {
                if (open.Contains(c))
                {
                    stack.Push(close[open.IndexOf(c)]);
                    deepest = Math.Max(deepest, stack.Count);
                }
                else if (stack.Count == 0 || stack.Pop() != c)
                {
                    wrong = true;
                }
            }
            string s = new(text.ToArray());
            bool taken = s.Length >= 4, balanced = !wrong && stack.Count == 0;
            Assert.Equal(!taken ? "" : balanced ? "Yes" : "No", Answer($"Are the brackets in {s} balanced?"));
            Assert.Equal(taken && balanced ? deepest.ToString() : "", Answer($"What is the maximum nesting depth of {s} here?"));
            string closers = taken && !wrong && stack.Count is > 0 and <= 16 ? string.Concat(stack) : "";
            Assert.Equal(closers, Answer($"Which closing brackets must be appended to {s} to balance it?"));
        }
    }
}
