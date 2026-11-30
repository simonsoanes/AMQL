using System.Text;

namespace Amql.Cli;

/// <summary>Pieces of the CLI's help text.</summary>
public static class CliHelp
{
    /// <summary>The help's text after its title line.</summary>
    public static string Text => Program.HelpBody;

    /// <summary>
    /// One command family's lines of the help: every line that starts <c>amql-cli &lt;family&gt;</c>, with the
    /// lines indented under it, in order. Null when the help has none.
    /// </summary>
    public static string? FamilyUsage(string help, string family)
    {
        var sb = new StringBuilder();
        bool inBlock = false;
        int indent = 0;
        foreach (string raw in help.Split('\n'))
        {
            string line = raw.TrimEnd('\r');
            string text = line.TrimStart();
            int at = line.Length - text.Length;
            if (text.StartsWith("amql-cli ", StringComparison.Ordinal))
            {
                string rest = text["amql-cli ".Length..];
                inBlock = rest == family || rest.StartsWith(family + " ", StringComparison.Ordinal);
                indent = at;
            }
            else if (!inBlock || text.Length == 0 || at <= indent)
            {
                inBlock = false;
                continue;
            }
            if (inBlock)
            {
                sb.AppendLine(line);
            }
        }
        return sb.Length == 0 ? null : sb.ToString().TrimEnd();
    }
}
