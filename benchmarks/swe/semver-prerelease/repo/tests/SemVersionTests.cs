using Xunit;

namespace Versioning.Tests;

public class SemVersionTests
{
    [Fact]
    public void ParsesParts()
    {
        var v = SemVersion.Parse("1.2.3-beta.1+sha.5");
        Assert.Equal(1, v.Major);
        Assert.Equal(3, v.Patch);
        Assert.Equal("beta.1", v.Prerelease);
        Assert.Equal("sha.5", v.Build);
    }

    [Fact]
    public void OrdersNumerically() => Assert.True(SemVersion.Parse("1.2.3") < SemVersion.Parse("1.10.0"));

    [Fact]
    public void RejectsGarbage() => Assert.Throws<FormatException>(() => SemVersion.Parse("1.2"));
}
