using System.Numerics;
using System.Text.RegularExpressions;
using Amql.Entail;
using Xunit;

namespace Amql.Tests;

/// <summary>scripts/entail/boolean.entail.txt: a Boolean function read as its truth table, and what
/// the Walsh-Hadamard and Möbius butterflies make of it.</summary>
public partial class EntailBooleanTests
{
    private static readonly Lazy<EntailProgram> Boolean = new(() =>
        // SAY = 1: with no model beside it the program says its answer outright.
        EntailCompiler.Compile(EntailConstants.Set(
            File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "boolean.entail.txt")), "SAY=1")));

    /// <summary>A digit is a token, a word takes the blank before it, and anything else stands alone.</summary>
    private static List<string> Cut(string text) => [.. Pieces().Matches(text).Select(m => m.Value)];

    [GeneratedRegex(@" ?[A-Za-z]+|_f| [=\-]|\d|.", RegexOptions.Singleline)]
    private static partial Regex Pieces();

    private static string Answer(string text) => new EntailStream(Boolean.Value).Answer(Cut(" " + text), limit: 8);

    [Theory]
    [InlineData("A Boolean function f(x1, x2, x3) has the truth table 00001101, listed for inputs 0 to 7 in order. What is its algebraic degree?", "3")]
    [InlineData("The truth table 01000001 gives a function of 3 variables. What is its algebraic degree?", "2")]
    [InlineData("Truth table: 0110. Its algebraic degree =", "1")]                               // x1 + x2
    [InlineData("Truth table: 1111. Its algebraic degree =", "0")]                               // the constant 1
    [InlineData("Truth table [0, 0, 0, 1]. Its algebraic degree =", "2")]                        // a list is a table too
    [InlineData("A Boolean function of 3 variables has the truth table 01000110 (inputs 0 to 7 in order). What is its nonlinearity?", "1")]
    [InlineData("A Boolean function of 4 variables has the truth table 0100111011111100 (inputs 0 to 15 in order). What is its nonlinearity?", "4")]
    [InlineData("The truth table 0000 0110 0110 1001 0000 0110 0110 1001 has 5 variables. What is its nonlinearity?", "4")]
    [InlineData("Truth table 0110. What is its nonlinearity?", "0")]                             // linear
    [InlineData("Truth table 10000000 (inputs 0 to 7 in order). What is its Walsh-Hadamard coefficient W(4)?", "-2")]
    [InlineData("Truth table 00101100 (inputs 0 to 7 in order). What is the Walsh coefficient for a = 3?", "2")]
    [InlineData("Truth table 1101010101011000. Its Walsh coefficient W_f(6) =", "0")]
    [InlineData("Truth table 0000000000000000. Its Walsh coefficient W(0) =", "16")]
    [InlineData("What is W(7) for the function with truth table 01101001?", "8")]                // the a before the table; parity lies wholly on a = 7
    public void ReadsATruthTable(string text, string answer) => Assert.Equal(answer, Answer(text));

    [Theory]
    [InlineData("Truth table 0110100. What is its algebraic degree?")]                           // seven bits are no table
    [InlineData("The number 01101001 is written in binary. What is its algebraic degree?")]      // nothing calls it a table
    [InlineData("Truth table 0000. What is its algebraic degree?")]                              // the zero function has none
    [InlineData("Truth table 0110. What is its Walsh coefficient W(4)?")]                        // two variables: a is 0 to 3
    [InlineData("Truth table 0110. What is its Walsh spectrum?")]                                // no a
    [InlineData("Truth table 01101001. What is its degree of balance?")]                         // not the algebraic degree
    public void SaysNothingWhenUnsure(string text) => Assert.Equal("", Answer(text));

    /// <summary>As written, the program forces nothing: every token is a preference the host weighs
    /// against its own model.</summary>
    [Fact]
    public void PrefersItsAnswerBesideAModel()
    {
        var p = EntailCompiler.Compile(File.ReadAllText(EntailTests.RepoFile("scripts", "entail", "boolean.entail.txt")));
        Assert.Empty(p.Emits);
        Assert.NotEmpty(p.Prefers);
        Assert.All(p.Prefers, f => Assert.False(f.Strict));
    }

    /// <summary>Random functions of 2 to 8 variables against the definitions: the Walsh sum over
    /// every input, and the Möbius sum over every subset.</summary>
    [Fact]
    public void AgreesWithTheDefinitions()
    {
        var random = new Random(20261217);
        for (int trial = 0; trial < 60; trial++)
        {
            int n = 2 + trial % 7, size = 1 << n;
            var f = Enumerable.Range(0, size).Select(_ => random.Next(2)).ToArray();
            int Walsh(int a) => Enumerable.Range(0, size).Sum(x => ((f[x] + BitOperations.PopCount((uint)(a & x))) & 1) == 0 ? 1 : -1);
            // (the coefficient of the monomial m: the XOR of f over the inputs inside m)
            int Coefficient(int m) => Enumerable.Range(0, size).Where(x => (x & ~m) == 0).Sum(x => f[x]) & 1;
            string table = "Truth table " + string.Concat(f) + ". ";

            int a = random.Next(size);
            Assert.Equal(Walsh(a).ToString(), Answer(table + $"What is its Walsh coefficient W({a})?"));
            int nonlinearity = size / 2 - Enumerable.Range(0, size).Max(k => Math.Abs(Walsh(k))) / 2;
            Assert.Equal(nonlinearity.ToString(), Answer(table + "What is its nonlinearity?"));
            var monomials = Enumerable.Range(0, size).Where(m => Coefficient(m) == 1).ToArray();
            string degree = monomials.Length == 0 ? "" : monomials.Max(m => BitOperations.PopCount((uint)m)).ToString();
            Assert.Equal(degree, Answer(table + "What is its algebraic degree?"));
        }
    }
}
