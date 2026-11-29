using Xunit;

namespace Expressions.Tests;

public class EvaluatorTests
{
    [Theory]
    [InlineData("1 + 2 * 3", 7.0)]
    [InlineData("(1 + 2) * 3", 9.0)]
    [InlineData("10 / 4", 2.5)]
    [InlineData("8 - 3 - 2", 3.0)]
    [InlineData("max(1, 7, 3) + min(4, 2)", 9.0)]
    [InlineData("sqrt(16) * abs(2 - 5)", 12.0)]
    public void Evaluates(string text, double expected) => Assert.Equal(expected, Evaluator.Evaluate(text));

    [Fact]
    public void Variables() => Assert.Equal(11.0, Evaluator.Evaluate("x * 2 + y", new Dictionary<string, double> { ["x"] = 4, ["y"] = 3 }));

    [Fact]
    public void UnknownVariable() => Assert.Throws<EvaluationException>(() => Evaluator.Evaluate("z + 1"));

    [Fact]
    public void ParseErrors()
    {
        Assert.Throws<ParseException>(() => Parser.Parse("1 +"));
        Assert.Throws<ParseException>(() => Parser.Parse("(1"));
        Assert.Throws<ParseException>(() => Parser.Parse("1 2"));
    }
}
