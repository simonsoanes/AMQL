using System.Globalization;

namespace Text;

public static class Slug
{
    /// <summary>Turns a title into a URL slug: lower case, words joined by '-'.</summary>
    public static string Slugify(string title)
    {
        var sb = new StringBuilder();
        bool gap = false;
        foreach (char c in title.Normalize(NormalizationForm.FormD))
        {
            if (CharUnicodeInfo.GetUnicodeCategory(c) == UnicodeCategory.NonSpacingMark)
            {
                continue;
            }
            char l = char.ToLowerInvariant(c);
            if (l is >= 'a' and <= 'z' or >= '0' and <= '9')
            {
                if (gap && sb.Length > 0) sb.Append('-');
                gap = false;
                sb.Append(l);
            }
            else
            {
                gap = true;
            }
        }
        return sb.ToString();
    }
}
