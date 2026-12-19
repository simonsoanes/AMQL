using System.Text;

namespace Amql.Cli;

/// <summary>
/// Word error rate between a reference and a hypothesis: word-level edit distance over the
/// reference's word count, after a light English normalisation (case, punctuation, hyphens and a
/// few spoken forms of abbreviations, so "Mr." matches a reference that spells out "mister").
/// </summary>
public static class WordErrorRate
{
    private static readonly Dictionary<string, string> Spoken = new()
    {
        ["mr"] = "mister", ["mrs"] = "missus", ["dr"] = "doctor", ["st"] = "saint", ["jr"] = "junior",
        ["sr"] = "senior", ["vs"] = "versus", ["&"] = "and",
    };

    /// <summary>The words of a text as they are compared.</summary>
    public static string[] Words(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (char c in text.ToLowerInvariant())
        {
            sb.Append(char.IsLetterOrDigit(c) || c == '\'' || c == '&' ? c : ' ');
        }
        return sb.ToString().Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Select(w => w.Trim('\''))
            .Where(w => w.Length > 0)
            .Select(w => Spoken.TryGetValue(w, out var s) ? s : w)
            .ToArray();
    }

    /// <summary>Substitutions, deletions and insertions to turn the reference into the hypothesis.</summary>
    public static int Errors(IReadOnlyList<string> reference, IReadOnlyList<string> hypothesis)
    {
        var row = new int[hypothesis.Count + 1];
        for (int j = 0; j <= hypothesis.Count; j++)
        {
            row[j] = j;
        }
        for (int i = 1; i <= reference.Count; i++)
        {
            int diagonal = row[0];
            row[0] = i;
            for (int j = 1; j <= hypothesis.Count; j++)
            {
                int above = row[j];
                row[j] = Math.Min(Math.Min(above + 1, row[j - 1] + 1),
                    diagonal + (reference[i - 1] == hypothesis[j - 1] ? 0 : 1));
                diagonal = above;
            }
        }
        return row[hypothesis.Count];
    }
}
