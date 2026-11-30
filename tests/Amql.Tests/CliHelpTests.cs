using Amql.Cli;

namespace Amql.Tests;

/// <summary><c>amql-cli &lt;command&gt; &lt;sub&gt; --help</c> prints that family's lines of the help.</summary>
public sealed class CliHelpTests
{
    [Fact]
    public void A_Family_Is_Its_Command_Lines_And_The_Lines_Indented_Under_Them()
    {
        string help = string.Join("\n",
            "Commands:",
            "  amql-cli distil fit <dir> --out <p>",
            "                  [--ridge 0.1]",
            "  amql-cli distiller <dir>",
            "  amql-cli memory info <pack>",
            "  amql-cli distil copy <dir>",
            "",
            "  distil moves what some messages tell the model");
        Assert.Equal(string.Join(Environment.NewLine,
            "  amql-cli distil fit <dir> --out <p>",
            "                  [--ridge 0.1]",
            "  amql-cli distil copy <dir>"), CliHelp.FamilyUsage(help, "distil"));
        Assert.Equal("  amql-cli memory info <pack>", CliHelp.FamilyUsage(help, "memory"));
        Assert.Null(CliHelp.FamilyUsage(help, "encode"));
    }

    [Fact]
    public void The_Real_Help_Has_The_Distil_And_Memory_Families()
    {
        string distil = CliHelp.FamilyUsage(CliHelp.Text, "distil")!;
        Assert.Contains("amql-cli distil fact <dir> --facts", distil);
        Assert.Contains("amql-cli distil protect", distil);
        Assert.DoesNotContain("amql-cli memory", distil);
        string memory = CliHelp.FamilyUsage(CliHelp.Text, "memory")!;
        Assert.Contains("amql-cli memory build", memory);
        Assert.Contains("amql-cli memory bench", memory);
        Assert.DoesNotContain("amql-cli distil", memory);
    }
}
