using Xunit;

namespace Ormesh.Tests;

public class TranslatorTests
{
    [Theory]
    [InlineData("The man sings.", "bargo lires")]
    [InlineData("The bear dies.", "obak khomur")]
    [InlineData("The woman swims.", "selit ghyzos")]
    [InlineData("The horse goes.", "pulat olur")]
    [InlineData("The hunter waits.", "zhivan ebes")]
    public void SimplestSentences(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("bargo lires", "The man sings.")]
    [InlineData("obak khomur", "The bear dies.")]
    [InlineData("zhivan ebes", "The hunter waits.")]
    public void SimplestSentencesBack(string ormesh, string english) => Assert.Equal(english, Translator.ToEnglish(ormesh));
}
