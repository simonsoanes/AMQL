using Xunit;

namespace Text.Tests;

public class SlugIssueTests
{
    [Fact]
    public void StripsAccents() => Assert.Equal("cafe-deja-vu", Slug.Slugify("Café Déjà Vu"));

    [Fact]
    public void CollapsesSeparators() => Assert.Equal("hello-world", Slug.Slugify("Hello,  World!"));

    [Fact]
    public void TrimsDashes() => Assert.Equal("leading-and-trailing", Slug.Slugify(" -Leading and trailing- "));

    [Fact]
    public void EmptyStaysEmpty() => Assert.Equal("", Slug.Slugify("  --  "));
}
