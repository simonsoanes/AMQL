namespace Text;

public static class Slug
{
    /// <summary>Turns a title into a URL slug: lower case, words joined by '-'.</summary>
    public static string Slugify(string title)
    {
        var sb = new StringBuilder();
        foreach (char c in title.ToLowerInvariant())
        {
            if (c >= 'a' && c <= 'z' || c >= '0' && c <= '9')
            {
                sb.Append(c);
            }
            else if (c == ' ' || c == '-' || c == '_')
            {
                sb.Append('-');
            }
        }
        return sb.ToString();
    }
}
