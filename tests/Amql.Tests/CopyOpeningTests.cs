using Amql.Cli;

namespace Amql.Tests;

/// <summary>The copy probe's first-token rule: a reply's first token is exempt as phrasing only when the
/// reply does not open with something the prompt shows.</summary>
public sealed class CopyOpeningTests
{
    [Theory]
    [InlineData("Here are some files:\nsrc/Money.cs\nlib/A.cs\n\nRepeat them.", "src/Money.cs\nlib/A.cs", true)]   // opens with a shown path
    [InlineData("Files:\n  src/Money.cs  \n", "  src/Money.cs\n", true)]                                         // trimmed on both sides
    [InlineData("Types: RecurrenceRule, Ledger. Name the first.", "RecurrenceRule", true)]                       // within a line
    [InlineData("The code defines `ThinkAhead`, `Merge`.", "ThinkAhead, Merge", true)]                           // quoted names, listed bare
    [InlineData("The code defines `ThinkAhead`, `Merge`.", "ThinkAhead, Merged", false)]                         // a name the prompt does not show
    [InlineData("Here are some files: a.cs, b.cs", "Sure, here they are", false)]                                // prose with a comma
    [InlineData("Here are some files:\nsrc/Money.cs\n", "I have these files:\nsrc/Money.cs", false)]              // phrasing first
    [InlineData("Here are some files:\nsrc/Money.cs\n", "src/money.cs", false)]                                   // not verbatim
    [InlineData("Here are some files:\nsrc/Money.cs\n", "\nsrc/Money.cs", false)]                                 // an empty first line shows nothing
    public void The_First_Token_Is_A_Copy_When_The_First_Line_Stands_In_The_Prompt(string prompt, string reply, bool copy) =>
        Assert.Equal(copy, CopyCase.OpensWithCopyOf(prompt, reply));

    [Fact]
    public void Every_Starter_Copy_Case_Opens_With_A_Copy()
    {
        string root = AppContext.BaseDirectory;
        while (!File.Exists(Path.Combine(root, "AMQL.slnx")))
        {
            root = Path.GetDirectoryName(root) ?? throw new InvalidOperationException("repository root not found");
        }
        var cases = CopyCase.Load(Path.Combine(root, "benchmarks", "copy", "names.jsonl"));
        Assert.All(cases, c => Assert.True(c.OpensWithCopy, c.Reply));
    }
}
