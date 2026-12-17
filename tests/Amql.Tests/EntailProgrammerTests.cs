using System.Globalization;
using System.Text.RegularExpressions;
using Amql.Entail;
using Xunit;

namespace Amql.Tests;

/// <summary>scripts/entail/programmer.entail.txt: the arithmetic of code read as a fold. Numbers in
/// decimal, hexadecimal and binary, the bitwise operators, offsets, sizes and checksums of bytes.</summary>
public partial class EntailProgrammerTests
{
    private static readonly Lazy<EntailProgram> Programmer = new(() =>
        // SAY = 1: beside a model the program prefers its answer, and asks the model how likely each
        // token is; with no model to ask it says the answer outright.
        EntailCompiler.Compile(EntailConstants.Set(
            File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "programmer.entail.txt")), "SAY=1")));

    /// <summary>Cuts a text the way a tokenizer with single-digit tokens does: a digit is a token, a
    /// word takes the blank before it, and so do the operators; the x of a prefix takes the letters
    /// after it and a run of letters is one token.</summary>
    private static List<string> Cut(string text) => [.. Pieces().Matches(text).Select(m => m.Value)];

    [GeneratedRegex(@" ?\*\*|</think>| ?<<| ?>>| [KMG]i(?=B)| ?[A-Za-z]+|\d| [=+\-*&|^%~(]|.", RegexOptions.Singleline)]
    private static partial Regex Pieces();

    // (a blank first: a number at the very start of a text has nothing before it to say it is not
    // the middle of a word, and no prompt starts with one)
    private static string Answer(string text) =>
        new EntailStream(Programmer.Value).Answer(Cut(" " + text), limit: 64);

    [Theory]
    [InlineData("0x10 + 0x3 =", " 0x13")]
    [InlineData("0xC220 | 0x8162 =", " 0xC362")]                     // letters in the case the text uses
    [InlineData("0xc220 | 0x8162 =", " 0xc362")]
    [InlineData("0xE3 & 0xC4 =", " 0xC0")]
    [InlineData("0x9915 ^ 0xBE1F =", " 0x270A")]
    [InlineData("0x99 << 7 =", " 0x4C80")]
    [InlineData("0xC8 >> 6 =", " 0x3")]
    [InlineData("1 << 20 =", " 1048576")]                             // decimal in, decimal out
    [InlineData("~0xCB & 0xFF =", " 0x34")]                           // two's complement, then the mask
    [InlineData("0xE52F6A - 0x3F2F93 =", " 0xA5FFD7")]
    [InlineData("(0x10 + 0x3) * 2 =", " 0x26")]
    [InlineData("0x10 + 3 * 2 =", " 0x16")]                           // * before +
    [InlineData("0b1010 | 0b0101 =", " 0b1111")]
    [InlineData("53303 ^ 49266 (bitwise XOR) =", "4165")]            // a caret between decimals, said to be XOR
    [InlineData("What is 0xFF in decimal?", "255")]
    [InlineData("What is 255 in hex?", "0xFF")]
    [InlineData("Convert 10 to binary.", "0b1010")]
    [InlineData("6899 bytes after 0xB3D3 =", " 0xCEC6")]
    [InlineData("16 bytes before 0x1000 =", " 0xFF0")]
    [InlineData("the XOR of the bytes 0x27, 0x01, 0x3a, 0x19 =", " 0x05")]   // a byte has two digits
    [InlineData("the sum of the bytes 15 E2 A8 B2 25 35 modulo 256 =", " 0xAB")]
    [InlineData("4 MiB =", "4194304")]
    [InlineData("0x10 + 0x3 = 0x1", "3")]                             // goes on from what was written
    [InlineData("0xC220 | 0x8162 = 0", "xC362")]
    [InlineData("0xC220 | 0x8162 = 0xC", "362")]
    [InlineData("1 << 20 = 1,048,", "576")]                           // and through a model's commas
    [InlineData("0xE3 & 0xC4?</think>C", "0")]                        // a reply that starts with a bare letter
    public void AnswersInTheBaseOfTheText(string text, string answer) => Assert.Equal(answer, Answer(text));

    [Theory]
    [InlineData("12 + 30 =")]                           // nothing of code about it: another program's sum
    [InlineData("2^5 =")]                               // a power as likely as an XOR
    [InlineData("0x10 / 2 + 0x3 =")]                    // division is not read
    [InlineData("0x10 + 0x3 | 0x4 =")]                  // operators of two kinds, and no brackets to say which first
    [InlineData("0x10 + =")]
    [InlineData("0x10 + 0x3) =")]                       // a bracket that closes nothing
    [InlineData("See src/0x10 + 0x3 =")]
    [InlineData("0x1G + 0x3 =")]
    [InlineData("0x9915 ^ 0xyz =")]                     // a 0 with a word joined to it is no zero
    [InlineData("0x10 + 0x3 = 0x2")]                    // what was written is not the answer
    [InlineData("0xFF is a byte.")]                     // a lone number, and no base asked
    [InlineData("the sum of the bytes 15 22 48 32 modulo 256 =")]   // nothing says these are hexadecimal
    [InlineData("0x10 + 0x3 is easy, and 7 =")]         // a number since the expression
    public void SaysNothingWhenUnsure(string text) => Assert.Equal("", Answer(text));

    /// <summary>As written, the program forces nothing: every token is a preference the host weighs
    /// against its own model.</summary>
    [Fact]
    public void PrefersItsAnswerBesideAModel()
    {
        var p = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "programmer.entail.txt")));
        Assert.Empty(p.Emits);
        Assert.NotEmpty(p.Prefers);
        Assert.All(p.Prefers, f => Assert.False(f.Strict));
    }

    /// <summary>Random expressions of one operator, in binary (whose digits every tokenizer cuts the
    /// same way), against the framework's integers.</summary>
    [Fact]
    public void AgreesWithIntegerArithmetic()
    {
        var random = new Random(20261217);
        string[] ops = ["+", "-", "&", "|", "^", "<<", ">>"];
        for (int n = 0; n < 200; n++)
        {
            string op = ops[n % ops.Length];
            bool shift = op is "<<" or ">>";
            long a = random.Next(1, 1 << random.Next(4, 31)), b = shift ? random.Next(1, 9) : random.Next(1, 1 << random.Next(4, 31));
            if (op == "-" && b > a)
            {
                (a, b) = (b, a);
            }
            long want = op switch
            {
                "+" => a + b, "-" => a - b, "&" => a & b, "|" => a | b, "^" => a ^ b, "<<" => a << (int)b, _ => a >> (int)b,
            };
            string right = shift ? b.ToString(CultureInfo.InvariantCulture) : "0b" + Convert.ToString(b, 2);
            Assert.Equal(want == 0 ? " 0" : " 0b" + Convert.ToString(want, 2), Answer($"0b{Convert.ToString(a, 2)} {op} {right} ="));
        }
    }
}
