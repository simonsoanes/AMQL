using Xunit;

namespace Data.Tests;

public class CsvTests
{
    [Fact]
    public void SplitsFields() => Assert.Equal(["a", "b", "c"], Csv.ParseLine("a,b,c"));

    [Fact]
    public void OtherDelimiter() => Assert.Equal(["1", "2"], Csv.ParseLine("1;2", ';'));

    [Fact]
    public void ParsesRecords()
    {
        var rows = Csv.Parse("a,b\r\n\nc,d\n");
        Assert.Equal(2, rows.Count);
        Assert.Equal(["c", "d"], rows[1]);
    }
}
