using Xunit;

namespace Versioning.Tests;

public class SemVersionIssueTests
{
    private static bool Less(string a, string b) => SemVersion.Parse(a) < SemVersion.Parse(b);

    [Fact]
    public void PrereleaseIsLower() => Assert.True(Less("1.0.0-alpha", "1.0.0"));

    [Fact]
    public void NumericIdentifiers() => Assert.True(Less("1.0.0-alpha.2", "1.0.0-alpha.10"));

    [Fact]
    public void NumericBelowText() => Assert.True(Less("1.0.0-alpha.1", "1.0.0-alpha.beta"));

    [Fact]
    public void FewerIdentifiersLower() => Assert.True(Less("1.0.0-alpha", "1.0.0-alpha.1"));

    [Fact]
    public void SpecExampleOrder()
    {
        string[] ordered = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"];
        var shuffled = ordered.Reverse().Select(SemVersion.Parse).ToList();
        shuffled.Sort();
        Assert.Equal(ordered, shuffled.Select(v => v.ToString()).ToList());
    }

    [Fact]
    public void BuildIgnored()
    {
        Assert.Equal(0, SemVersion.Parse("1.0.0+a").CompareTo(SemVersion.Parse("1.0.0+b")));
        Assert.True(SemVersion.Parse("1.0.0+a").Equals(SemVersion.Parse("1.0.0+b")));
        Assert.Equal(SemVersion.Parse("1.0.0+a").GetHashCode(), SemVersion.Parse("1.0.0+b").GetHashCode());
    }
}
