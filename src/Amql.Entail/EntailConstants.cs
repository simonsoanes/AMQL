using System.Text.RegularExpressions;

namespace Amql.Entail;

/// <summary>
/// Sets a program's constants before it compiles: <c>NAME=VALUE[,NAME=VALUE…]</c>, as
/// <c>entail adapter --const</c> takes them, so a number chosen for one partner (stop-circling's
/// reasoning budget was chosen on a 0.8B) or a text (checkpoint's NOTE) is set for another without
/// editing the program.
/// </summary>
public static class EntailConstants
{
    // A comma starts another pair only where NAME= follows it, so a text may hold commas.
    private static readonly Regex Pairs = new(@",(?=\s*[A-Za-z_][A-Za-z0-9_]*\s*=)", RegexOptions.CultureInvariant);

    /// <summary>The source with each named <c>const</c> line's value replaced. Each must name a
    /// const the program declares. A text constant (<c>const NOTE = "…"</c>) takes the value as
    /// its text: quoted here unless it already is, with a quote inside written <c>\q</c>.</summary>
    public static string Set(string source, string? spec)
    {
        if (string.IsNullOrWhiteSpace(spec))
        {
            return source;
        }
        foreach (string pair in Pairs.Split(spec).Select(p => p.Trim()).Where(p => p.Length > 0))
        {
            int eq = pair.IndexOf('=');
            if (eq <= 0 || eq == pair.Length - 1)
            {
                throw new EntailException($"--const takes NAME=VALUE, not '{pair}'");
            }
            string name = pair[..eq].Trim(), value = pair[(eq + 1)..].Trim();
            var line = new Regex(@"^(\s*const\s+" + Regex.Escape(name) + @"\s*=\s*)(""[^""\r\n]*""|[^#\r\n]*)", RegexOptions.Multiline);
            var match = line.Match(source);
            if (!match.Success)
            {
                throw new EntailException($"--const {name}: the program declares no const {name}");
            }
            if (match.Groups[2].Value.StartsWith('"') && !(value.Length >= 2 && value[0] == '"' && value[^1] == '"'))
            {
                value = "\"" + value.Replace("\"", "\\q", StringComparison.Ordinal) + "\"";
            }
            // The spacing before a trailing comment stays.
            source = line.Replace(source, m => m.Groups[1].Value + value + m.Groups[2].Value[m.Groups[2].Value.TrimEnd().Length..], 1);
        }
        return source;
    }
}
