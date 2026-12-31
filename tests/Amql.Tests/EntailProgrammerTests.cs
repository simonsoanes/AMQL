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
        // Its hexadecimal tokens are those of the tokenizer the tests cut their texts with.
        EntailCompiler.Compile(EntailConstants.Set(
            File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "programmer.entail.txt")), "SAY=1"),
            vocabulary: EntailTestVocabulary.Of(typeof(EntailProgrammerTests), text => Cut(text).Concat(Cut(" " + text)))));

    /// <summary>Cuts a text the way a tokenizer with single-digit tokens does: a digit is a token, a
    /// word takes the blank before it, and so do the operators; the x of a prefix takes the letters
    /// after it and a run of letters is one token.</summary>
    private static List<string> Cut(string text) => [.. Pieces().Matches(text).Select(m => m.Value)];

    [GeneratedRegex(@" ?\*\*|</think>| ?<<| ?>>|\^\{-|\^\{|\^-| [KMG]i(?=B)| ?[A-Za-z]+|\d| [=+\-*&|^%~(]|.", RegexOptions.Singleline)]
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
    // a token of three or four letters is read at its own place and no other
    [InlineData("0x4DF9 | 0xF3E2 = 0xFFF", "B")]
    [InlineData("0xBEEF ^ 0x1234 = 0xAC", "DB")]
    [InlineData("0xFFF0 ^ 0x1234 = 0xEDC", "4")]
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
    [InlineData("0xBEEF ^ 0x1234 = 0xACE")]             // nor is this, though it is only 5 from it
    [InlineData("0x4DF9 | 0xF3E2 = 0xFFF9")]
    [InlineData("0x4DF9 | 0xF3E2 = 0xFFE")]
    [InlineData("0xF0F0F0 | 0x0F0F00 = 0xFFFFE")]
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

    /// <summary>After the 0 of an answer that goes on with a letter, the x is offered with its letters and
    /// not alone: after a lone x a model takes the letters for a word (ACE, for 0xACDB).</summary>
    [Theory]
    [InlineData("0xBEEF ^ 0x1234 = 0", "xAC")]
    [InlineData("0x9915 ^ 0xBE1F = 0", "x")]
    [InlineData("the XOR of the bytes 0x27, 0x01, 0x3a, 0x16 = 0", "x")]    // 0x0A: a 0 follows the x
    public void OffersTheXWithTheLettersAfterIt(string text, string first)
    {
        var p = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "programmer.entail.txt")),
            vocabulary: EntailTestVocabulary.Of(typeof(EntailProgrammerTests), t => Cut(t).Concat(Cut(" " + t))));
        var stream = new EntailStream(p);
        double[] row = [];
        foreach (string token in Cut(" " + text))
        {
            row = stream.Step(token);
        }
        var offered = p.Prefers.Where(f => row[f.Lane] > 0.5).Select(f => f.Text).ToList();
        Assert.Equal(first, offered[0]);
        Assert.Equal(first == "x", offered.Contains("x"));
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

    // A field of 2^n elements: a number is a polynomial over GF(2), + is XOR, and a product is
    // reduced by the field's polynomial. (Said with no model beside it, the blank before an answer
    // follows the form of the sentence, and is not what these are about.)
    [Theory]
    [InlineData("In GF(2^8) with polynomial 0x11B, 0x57 * 0x83 =", "0xC1")]
    [InlineData("In GF(2^8) with the AES polynomial x^8 + x^4 + x^3 + x + 1, what is 0x57 * 0x83?", "0xC1")]
    [InlineData("0x57 * 0x83 mod 0x11B in GF(2^8) =", "0xC1")]                 // the field named last
    [InlineData("In GF(2^8), 0x57 * 0x83 mod 0x11B =", "0xC1")]
    [InlineData("Multiply 0x57 by 0x83 in GF(2^8) modulo 0x11B.", "0xC1")]
    [InlineData("What is the product of 0x57 and 0x83 in the AES finite field GF(2^8)?", "0xC1")]   // AES names its polynomial
    [InlineData("In GF(2^8) with m(x) = x^{8}+x^{4}+x^{3}+x+1, 0x57 * 0x83 =", "0xC1")]
    [InlineData("In GF(2^8) with polynomial 0x11D, 0x57 * 0x83 =", "0x31")]    // another polynomial, another field
    [InlineData("In GF(2^8) with polynomial 0x11B, 0x57 * 0x83 + 0x02 * 0x03 =", "0xC7")]
    [InlineData("In GF(2^8) with polynomial 0x11B, 0x57 * x =", "0xAE")]
    [InlineData("What is 0x57 + 0x83 in GF(2^8)?", "0xD4")]                      // a sum needs no polynomial
    [InlineData("Add 0x57 and 0x83 in GF(2^8).", "0xD4")]
    [InlineData("Find the inverse of 0x53 in GF(2^8) modulo 0x11B.", "0xCA")]
    [InlineData("In GF(2^8) with reduction polynomial 0x11B, compute 0x53^-1 =", "0xCA")]
    [InlineData("In GF(2^8) with polynomial 0x11D, inv(0x7E) =", "0xFE")]
    [InlineData("What is the square root of 0x7E in GF(2^8) with the irreducible polynomial x^8 + x^4 + x^3 + x + 1?", "0xDE")]
    [InlineData("In GF(2^8) with polynomial 0x11D, sqrt(0x7E) =", "0xB2")]
    [InlineData("In GF(2^4) with the irreducible polynomial x^4 + x + 1, what is 0xD * 0x6?", "0x8")]
    [InlineData("Multiply 0xD by 0x6 in GF(16) modulo 0x13.", "0x8")]
    [InlineData("0x57 * 0x83 =", "0x2C85")]                                     // no field: integers, as before
    [InlineData("In GF(3^2), 0x57 + 0x83 =", "0xDA")]                           // not a field of characteristic 2
    public void ComputesInAFieldOfTwoToTheN(string text, string answer) => Assert.Equal(answer, Answer(text).TrimStart());

    [Theory]
    [InlineData("In GF(2^8), 0x57 * 0x83 =")]                                    // no polynomial: which field?
    [InlineData("In GF(2^8) with polynomial 0x11B, the inverse of 0x00 =")]      // zero has none
    [InlineData("In GF(2^8) with polynomial 0x11A, 0x57 * 0x83 =")]              // an even polynomial makes no field
    [InlineData("In GF(2^8) with polynomial x^8 + 1, the inverse of 0x03 =")]    // reducible, and 3 has no inverse there
    [InlineData("In GF(2^8) with polynomial 0x13, 0x57 * 0x83 =")]               // degree 4 in a field of 2^8
    [InlineData("In GF(2^8) with polynomial 0x11B, 0x57 * 0x83 * 0x02 =")]       // three factors are not read
    public void SaysNothingInAFieldItCannotBeSureOf(string text) => Assert.Equal("", Answer(text));

    /// <summary>Random products, inverses and square roots in random fields, in binary, against
    /// the definitions worked out the slow way.</summary>
    [Fact]
    public void AgreesWithFieldArithmetic()
    {
        static int Degree(int p) => 31 - int.LeadingZeroCount(p);
        static int Reduce(int a, int p)
        {
            for (int d = Degree(p); a != 0 && Degree(a) >= d;)
            {
                a ^= p << (Degree(a) - d);
            }
            return a;
        }
        static int Multiply(int a, int b, int p)
        {
            int product = 0;
            for (int i = 0; i < 16; i++)
            {
                product ^= (b >> i & 1) != 0 ? a << i : 0;
            }
            return Reduce(product, p);
        }
        static string Binary(int v) => "0b" + Convert.ToString(v, 2);

        var random = new Random(20261217);
        for (int n = 0; n < 150; n++)
        {
            int bits = random.Next(2, 9);
            // (irreducible: no polynomial of lower degree divides it)
            var irreducible = Enumerable.Range(1 << bits, 1 << bits)
                .Where(p => Enumerable.Range(2, (1 << (bits / 2 + 1)) - 2).All(q => Reduce(p, q) != 0)).ToArray();
            int poly = irreducible[random.Next(irreducible.Length)];
            int a = random.Next(1, 1 << bits), b = random.Next(1, 1 << bits);
            string field = $"In GF(2^{bits}) with polynomial {Binary(poly)}, ";
            var (question, want) = (n % 3) switch
            {
                0 => ($"{Binary(a)} * {Binary(b)} =", Multiply(a, b, poly)),
                1 => ($"inv({Binary(a)}) =", Enumerable.Range(1, (1 << bits) - 1).Single(v => Multiply(a, v, poly) == 1)),
                _ => ($"sqrt({Binary(a)}) =", Enumerable.Range(0, 1 << bits).Single(v => Multiply(v, v, poly) == a)),
            };
            Assert.Equal(want == 0 ? "0" : Binary(want), Answer(field + question).TrimStart());
        }
    }
}
