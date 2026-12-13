using Xunit;

namespace Ormesh.Tests;

public class EnglishSubsetTests
{
    [Theory]
    [InlineData("The man sings.")]
    [InlineData("The two old women did not see us (exclusive), reportedly.")]
    [InlineData("Did the 35 old women see the 71 black dogs?")]
    [InlineData("My mother's two small cats will not eat the wet fish, apparently.")]
    [InlineData("The dog that the woman saw slept.")]
    [InlineData("I do not know the 4 hunters' horses that you (plural) will take.")]
    [InlineData("Will we (dual inclusive) not follow the wolf that bit our (exclusive) father's friend?")]
    public void WriterGivesBackWhatParserRead(string english) => Assert.Equal(english, EnglishWriter.Write(EnglishParser.Parse(english)));

    [Fact]
    public void ParsesStructure()
    {
        var sentence = EnglishParser.Parse("The dog that the 3 women saw does not fear your (dual) big cat, reportedly.");
        Assert.Equal("fear", sentence.Verb);
        Assert.Equal(Tense.Present, sentence.Tense);
        Assert.True(sentence.Negative);
        Assert.False(sentence.Question);
        Assert.Equal(Evidential.Reported, sentence.Evidential);
        Assert.Equal("dog", sentence.Subject.Noun);
        var clause = sentence.Subject.Relative!;
        Assert.False(clause.HeadIsSubject);
        Assert.Equal("see", clause.Verb);
        Assert.Equal(Tense.Past, clause.Tense);
        Assert.Equal(3, clause.Other!.Numeral);
        Assert.Equal(Number.Plural, clause.Other.Number);
        var target = sentence.Object!;
        Assert.Equal("cat", target.Noun);
        Assert.Equal("big", Assert.Single(target.Adjectives));
        Assert.True(target.Possessor!.IsPronoun);
        Assert.Equal(Person.Second, target.Possessor.Person);
        Assert.Equal(Number.Dual, target.Possessor.Number);
    }

    [Theory]
    [InlineData("The man sing.")]
    [InlineData("The man sees.")]
    [InlineData("The 2 men sing.")]
    [InlineData("the man sings.")]
    [InlineData("The man sings")]
    public void RejectsWhatIsOutsideTheSubset(string english) => Assert.Throws<FormatException>(() => EnglishParser.Parse(english));
}
