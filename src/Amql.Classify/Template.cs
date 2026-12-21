using System.Text;

namespace Amql.Classify;

/// <summary>
/// A text with fields: <c>{column}</c> is replaced by a value, <c>{{</c> and <c>}}</c> are literal braces.
/// A field name is everything between the braces, trimmed of spaces. Parsing checks the braces, so a bad
/// template is found when the rules load.
/// </summary>
public sealed class Template
{
    private readonly (string? Literal, string? Field)[] _parts;

    private Template(string text, (string? Literal, string? Field)[] parts)
    {
        Text = text;
        _parts = parts;
        Fields = parts.Where(p => p.Field is not null).Select(p => p.Field!).Distinct(StringComparer.Ordinal).ToList();
    }

    public string Text { get; }

    /// <summary>The fields the template uses, each once, in order of first use.</summary>
    public IReadOnlyList<string> Fields { get; }

    public static Template Parse(string text) =>
        TryParse(text, out var template, out string? error) ? template! : throw new FormatException(error);

    /// <summary>Parses a template; on failure <paramref name="error"/> says what is wrong in words.</summary>
    public static bool TryParse(string? text, out Template? template, out string? error)
    {
        text ??= "";
        var parts = new List<(string?, string?)>();
        var literal = new StringBuilder();
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (c == '{' && i + 1 < text.Length && text[i + 1] == '{')
            {
                literal.Append('{');
                i++;
            }
            else if (c == '}' && i + 1 < text.Length && text[i + 1] == '}')
            {
                literal.Append('}');
                i++;
            }
            else if (c == '{')
            {
                int close = text.IndexOf('}', i + 1);
                int nextOpen = text.IndexOf('{', i + 1);
                if (close < 0 || (nextOpen >= 0 && nextOpen < close))
                {
                    template = null;
                    error = $"the '{{' at character {i + 1} is not closed (write {{{{ for a literal brace)";
                    return false;
                }
                string field = text[(i + 1)..close].Trim();
                if (field.Length == 0)
                {
                    template = null;
                    error = $"the braces at character {i + 1} name no column";
                    return false;
                }
                if (literal.Length > 0)
                {
                    parts.Add((literal.ToString(), null));
                    literal.Clear();
                }
                parts.Add((null, field));
                i = close;
            }
            else if (c == '}')
            {
                template = null;
                error = $"the '}}' at character {i + 1} closes nothing (write }}}} for a literal brace)";
                return false;
            }
            else
            {
                literal.Append(c);
            }
        }
        if (literal.Length > 0)
        {
            parts.Add((literal.ToString(), null));
        }
        template = new Template(text, parts.ToArray());
        error = null;
        return true;
    }

    /// <summary>The text with each field replaced by its value; a field with no value is empty.</summary>
    public string Render(Func<string, string?> value)
    {
        if (_parts.Length == 1 && _parts[0].Literal is { } only)
        {
            return only;
        }
        var sb = new StringBuilder();
        foreach (var (lit, field) in _parts)
        {
            sb.Append(lit ?? value(field!) ?? "");
        }
        return sb.ToString();
    }

    public override string ToString() => Text;
}
