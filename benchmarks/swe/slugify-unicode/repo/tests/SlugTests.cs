using Xunit;

namespace Text.Tests;

public class SlugTests
{
    [Fact]
    public void LowerCasesAndJoinsWords() => Assert.Equal("hello-world", Slug.Slugify("Hello World"));

    [Fact]
    public void KeepsDigits() => Assert.Equal("abc123", Slug.Slugify("abc123"));
}
