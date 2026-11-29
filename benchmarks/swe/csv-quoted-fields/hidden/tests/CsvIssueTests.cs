using Xunit;

namespace Data.Tests;

public class CsvIssueTests
{
    [Fact]
    public void QuotedDelimiter() => Assert.Equal(["a", "b,c", "d"], Csv.ParseLine("a,\"b,c\",d"));

    [Fact]
    public void DoubledQuotes() => Assert.Equal(["say \"hi\"", "x"], Csv.ParseLine("\"say \"\"hi\"\"\",x"));

    [Fact]
    public void QuotedLineBreak()
    {
        var rows = Csv.Parse("id,note\n1,\"two\nlines\"\n2,plain\n");
        Assert.Equal(3, rows.Count);
        Assert.Equal(["1", "two\nlines"], rows[1]);
        Assert.Equal(["2", "plain"], rows[2]);
    }

    [Fact]
    public void EmptyQuotedField() => Assert.Equal(["", "a"], Csv.ParseLine("\"\",a"));

    [Fact]
    public void UnclosedQuoteThrows() => Assert.Throws<FormatException>(() => Csv.ParseLine("a,\"b"));
}
