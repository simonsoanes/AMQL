using System.Numerics;
using System.Text;
using Amql.Entail;
using Xunit;

namespace Amql.Tests;

/// <summary>scripts/entail/calculator.entail.txt: whole-number expressions read
/// left to right as a fold, answered at the `=`.</summary>
public class EntailCalculatorTests
{
    private static readonly Lazy<EntailProgram> Calculator = new(() =>
        // SAY = 1: beside a model the program prefers its answer, and asks the model how likely each
        // token is; with no model to ask it says the answer outright.
        EntailCompiler.Compile(EntailConstants.Set(
            File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "calculator.entail.txt")), "SAY=1")));

    /// <summary>Cuts a text the way a tokenizer with single-digit tokens does:
    /// a digit is a token, a blank joins the mark after it, a blank before a
    /// digit stands alone, and a run of brackets and operators is one token.</summary>
    private static List<string> Cut(string text)
    {
        const string marks = "()+-*/=×";
        var tokens = new List<string>();
        int i = 0;
        while (i < text.Length)
        {
            char c = text[i];
            if (c == ' ' && i + 1 < text.Length && marks.Contains(text[i + 1]))
            {
                int j = i + 1;
                while (j < text.Length && j - i <= 3 && marks.Contains(text[j]) && Joins(text, i + 1, j))
                {
                    j++;
                }
                tokens.Add(text[i..j]);
                i = j;
            }
            else if (marks.Contains(c))
            {
                int j = i;
                while (j < text.Length && j - i < 3 && marks.Contains(text[j]) && Joins(text, i, j))
                {
                    j++;
                }
                tokens.Add(text[i..j]);
                i = j;
            }
            else
            {
                tokens.Add(c.ToString());
                i++;
            }
        }
        return tokens;

        // Only brackets join their neighbours here: `((`, `))`, `)*(` is left apart.
        static bool Joins(string s, int start, int at) =>
            at == start || ((s[at] is '(' or ')') && s[at] == s[at - 1]);
    }

    private static string Answer(string text) =>
        new EntailStream(Calculator.Value).Answer(Cut(text), limit: 40);

    [Theory]
    [InlineData("so 2 + 8 + 4 =", " 14")]                       // the whole chain, not its last two numbers
    [InlineData(" 6 * 7 - 6 =", " 36")]
    [InlineData(" 2 + 3 * 4 =", " 14")]                         // times binds tighter
    [InlineData(" 20 - 5 - 3 =", " 12")]                        // left to right
    [InlineData(" 48 / 4 / 3 =", " 4")]
    [InlineData(" (4 + 6) * 2 - 6 =", " 14")]
    [InlineData(" 3 * (2 + (4 - 1) * 5) - -2 =", " 53")]
    [InlineData(" 4 * ((37 + 0) * 3) / 4 =", " 111")]           // `((` is one token
    [InlineData(" 48291 × 9173 =", " 442973343")]
    [InlineData(" 999999999999999 + 0 =", " 999999999999999")]  // exact to fifteen digits
    [InlineData(" 9550209 * 497089 =", " 4747303841601")]
    [InlineData(" 3 - 10 =", " -7")]
    [InlineData(" 2 * - (3 + 4) =", " -14")]
    [InlineData(" 1,234 * 5 =", " 6170")]
    [InlineData(" 1,000,000 - 1 =", " 999999")]
    [InlineData(" 100 / 8 =", " 12.5")]
    [InlineData(" 1 / 64 =", " 0.015625")]
    [InlineData("= -3 / 8 =", " -0.375")]
    [InlineData("x 12+5=", "17")]                                // no blank before `=`, none after
    [InlineData(" 2 + 8 = 10 + 4 =", " 14")]                    // a running total
    [InlineData("1. 12 + 30 = 42\n2. 7 * 8 =", " 56")]          // a second question in the same text
    [InlineData("a) 15 × 15 = 225, b) 144 / 12 =", " 12")]
    [InlineData(" 5 - 30 = -2", "5")]                           // goes on from what was written, ` -` in one token
    [InlineData(" 1,015 * 1,716 = 1,741,", "740")]              // and through a model's commas
    [InlineData("\n- 3 + 4 =", " 7")]                           // a list bullet is not a minus sign
    [InlineData("\n    * 6 * 7 =", " 42")]                      // nor a times sign, indented or not
    [InlineData("| 3 + 4 =", " 7")]                             // in a table
    public void AnswersAnExpression(string text, string answer) => Assert.Equal(answer, Answer(text));

    [Theory]
    [InlineData(" 7 =")]                    // nothing to work out
    [InlineData("Solve 2x + 3 =")]
    [InlineData(" x + 2 + 3 =")]
    [InlineData(" 3.5 + 2 =")]
    [InlineData(" 2^10 + 3 =")]
    [InlineData(" 10% + 5 =")]
    [InlineData(" f(3) + 2 =")]
    [InlineData(" 2(3 + 4) =")]             // a bracket straight after a number
    [InlineData(" 5 km + 3 km =")]
    [InlineData(" 10:30 + 15 =")]
    [InlineData(" 1/2 + 1/3 =")]            // a quotient that is not whole may only stand alone
    [InlineData(" 10 / 3 =")]               // does not end
    [InlineData(" 5 / 0 + 1 =")]
    [InlineData(" (3 + 4 =")]               // a bracket still open
    [InlineData(" 3 + 4) =")]
    [InlineData(" 3 + + 4 =")]
    [InlineData(" 1,23 + 4 =")]             // not grouped in threes
    [InlineData(" 31622776 * 31622776 =")]  // past fifteen digits
    [InlineData(" 999999999999999 + 1 =")]
    [InlineData(" -3 / 8 =")]               // a minus sign with nothing before it to make it a sign
    [InlineData(" 1,015 * 1,716 = 2")]       // what was written is not the answer: nothing more to say
    [InlineData("\n-5 + 3 =")]              // at the start of a line: a list mark has a blank after it
    public void SaysNothingWhenUnsure(string text) => Assert.Equal("", Answer(text));

    /// <summary>As written, the program forces nothing: every token of an answer is a preference the
    /// host weighs against its own model, so a model that means to write a step can.</summary>
    [Fact]
    public void PrefersItsAnswerBesideAModel()
    {
        var p = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "calculator.entail.txt")));
        Assert.Empty(p.Emits);
        // each digit as the answer's first and as a later one, the sign alone and after a blank,
        // the point, the blank, and a comma between groups
        Assert.Equal(25, p.Prefers.Count);
        Assert.All(p.Prefers, f => Assert.False(f.Strict));
    }

    /// <summary>Random expressions against exact arithmetic: wherever the
    /// program speaks it is right, and it speaks for every expression that
    /// stays whole and within fifteen digits.</summary>
    [Fact]
    public void AgreesWithExactArithmetic()
    {
        var random = new Random(20261216);
        int spoke = 0;
        for (int n = 0; n < 300; n++)
        {
            string expression = Expression(random, 0, random.Next(1, 7));
            string said = Answer(" " + expression + " =").Trim();
            BigInteger? want = Evaluate(expression);
            if (want is { } value)
            {
                Assert.True(said == value.ToString(), $"{expression} = {value}, said '{said}'");
                spoke++;
            }
            else
            {
                Assert.True(said.Length == 0 || said.Contains('.'), $"{expression}: said '{said}'");
            }
        }
        Assert.True(spoke > 100, $"only {spoke} of 300 expressions were ones to answer");
    }

    private static string Expression(Random random, int depth, int digits)
    {
        var sb = new StringBuilder();
        int terms = random.Next(2, 6);
        for (int i = 0; i < terms; i++)
        {
            if (i > 0)
            {
                sb.Append(' ').Append("++--**/"[random.Next(7)]).Append(' ');
            }
            if (depth < 3 && random.Next(5) == 0)
            {
                sb.Append('(').Append(Expression(random, depth + 1, digits)).Append(')');
            }
            else
            {
                long value = random.NextInt64(0, (long)Math.Pow(10, random.Next(1, digits + 1)));
                sb.Append(i > 0 && random.Next(12) == 0 ? "-" + value : value.ToString());
            }
        }
        return sb.ToString();
    }

    /// <summary>The value, or null where the program is to keep quiet (or may
    /// give a decimal): a division with a remainder, or by zero, or a value
    /// or product the program does not hold.</summary>
    private static BigInteger? Evaluate(string text)
    {
        int at = 0;
        var limit = BigInteger.Pow(10, 15);
        try
        {
            return Sum();
        }
        catch (ArithmeticException)
        {
            return null;
        }

        void Blanks()
        {
            while (at < text.Length && text[at] == ' ')
            {
                at++;
            }
        }

        BigInteger Checked(BigInteger v) => BigInteger.Abs(v) < limit ? v : throw new ArithmeticException();

        BigInteger Operand()
        {
            Blanks();
            bool negative = false;
            if (text[at] == '-')
            {
                negative = true;
                at++;
                Blanks();
            }
            BigInteger v;
            if (text[at] == '(')
            {
                at++;
                v = Sum();
                Blanks();
                at++;
            }
            else
            {
                int start = at;
                while (at < text.Length && char.IsAsciiDigit(text[at]))
                {
                    at++;
                }
                v = BigInteger.Parse(text[start..at]);
            }
            return negative ? -v : v;
        }

        BigInteger Sum()
        {
            BigInteger sum = 0, term = Operand();
            bool minus = false;
            while (true)
            {
                Blanks();
                if (at >= text.Length || text[at] == ')')
                {
                    return Checked(minus ? sum - term : sum + term);
                }
                char op = text[at++];
                if (op is '+' or '-')
                {
                    sum = Checked(minus ? sum - term : sum + term);
                    minus = op == '-';
                    term = Operand();
                }
                else if (op == '*')
                {
                    var v = Operand();
                    // the program turns a product away by the digits of its factors
                    if (Digits(term) + Digits(v) >= 16)
                    {
                        throw new ArithmeticException();
                    }
                    term = Checked(term * v);
                }
                else
                {
                    var v = Operand();
                    if (v.IsZero || !(term % v).IsZero)
                    {
                        throw new ArithmeticException();
                    }
                    term /= v;
                }
            }
        }

        static int Digits(BigInteger v) => v.IsZero ? 0 : BigInteger.Abs(v).ToString().Length;
    }
}
