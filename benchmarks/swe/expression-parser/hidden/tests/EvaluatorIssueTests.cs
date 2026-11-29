using Xunit;

namespace Expressions.Tests;

public class EvaluatorIssueTests
{
    [Theory]
    [InlineData("-3 + 5", 2.0)]
    [InlineData("-(1 + 2)", -3.0)]
    [InlineData("--4", 4.0)]
    [InlineData("+2 - -2", 4.0)]
    [InlineData("3 * -2", -6.0)]
    public void UnaryOperators(string text, double expected) => Assert.Equal(expected, Evaluator.Evaluate(text));

    [Fact]
    public void UnaryOnVariable() => Assert.Equal(-8.0, Evaluator.Evaluate("2 * -x", new Dictionary<string, double> { ["x"] = 4 }));

    [Theory]
    [InlineData("2^10", 1024.0)]
    [InlineData("2^3^2", 512.0)]
    [InlineData("-2^2", -4.0)]
    [InlineData("2^-1", 0.5)]
    [InlineData("3 * 2^2", 12.0)]
    [InlineData("(-2)^2", 4.0)]
    public void Power(string text, double expected) => Assert.Equal(expected, Evaluator.Evaluate(text));

    [Theory]
    [InlineData("1 + * 2", 4)]
    [InlineData("(1 + 2", 6)]
    [InlineData("2 $ 3", 2)]
    [InlineData("1 2", 2)]
    [InlineData("max(1,", 6)]
    [InlineData("", 0)]
    public void ErrorPositions(string text, int position)
    {
        var e = Assert.Throws<ParseException>(() => Parser.Parse(text));
        Assert.Equal(position, e.Position);
    }
}
