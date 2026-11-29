using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;

namespace Amql.Bench.Tools;

/// <summary>
/// A text file as lines with content-addressed anchors, <c>L&lt;line&gt;:&lt;hash&gt;</c>:
/// the hash is the first six hex digits of the SHA-256 of the line's text, so
/// an edit names the line it means without repeating it, and is refused when
/// the line has changed since it was read.
/// </summary>
internal sealed class LineFile
{
    public const char Bar = '│';

    public List<string> Lines { get; }
    public string Eol { get; }
    public bool FinalNewline { get; }

    private LineFile(List<string> lines, string eol, bool finalNewline)
    {
        Lines = lines;
        Eol = eol;
        FinalNewline = finalNewline;
    }

    public static LineFile Parse(string text)
    {
        int crlf = Regex.Matches(text, "\r\n").Count;
        int lf = text.Count(c => c == '\n');
        string eol = crlf > 0 && crlf >= lf ? "\r\n" : "\n";
        string normal = text.Replace("\r\n", "\n");
        bool final = normal.EndsWith('\n');
        if (final)
        {
            normal = normal[..^1];
        }
        return new LineFile(normal.Split('\n').ToList(), eol, final);
    }

    public LineFile With(List<string> lines) => new(lines, Eol, FinalNewline);

    public string Text => string.Join(Eol, Lines) + (FinalNewline ? Eol : "");

    public static string Hash(string line)
    {
        byte[] digest = SHA256.HashData(Encoding.UTF8.GetBytes(line.TrimEnd('\r')));
        return Convert.ToHexString(digest, 0, 3).ToLowerInvariant();
    }

    public string Anchor(int line) => $"L{line}:{Hash(Lines[line - 1])}";

    public string Anchored(int line) => $"{Anchor(line)}{Bar}{Lines[line - 1]}";

    public string Header => $"# {Lines.Count} {(Lines.Count == 1 ? "line" : "lines")} · {(Eol == "\r\n" ? "CRLF" : "LF")} · " +
                            (FinalNewline ? "final-newline" : "no-final-newline");

    /// <summary>Lines with their anchors, around the given 1-based ranges (±context), gaps shown as '⋯'.</summary>
    public string Window(IEnumerable<(int Start, int End)> ranges, int context, int maxLines = 80)
    {
        var keep = new SortedSet<int>();
        foreach (var (start, end) in ranges)
        {
            for (int i = Math.Max(1, start - context); i <= Math.Min(Lines.Count, end + context); i++)
            {
                keep.Add(i);
            }
        }
        var output = new List<string>();
        int previous = 0, shown = 0;
        foreach (int i in keep)
        {
            if (shown == maxLines)
            {
                output.Add("⋯ (window truncated; re-read for more)");
                break;
            }
            if (previous != 0 && i != previous + 1)
            {
                output.Add("⋯");
            }
            output.Add(Anchored(i));
            previous = i;
            shown++;
        }
        return string.Join('\n', output);
    }

    private static readonly HashSet<string> BraceLanguages = new(StringComparer.OrdinalIgnoreCase)
    {
        ".cs", ".java", ".kt", ".ts", ".tsx", ".js", ".go", ".rs", ".cpp", ".c", ".h", ".hpp", ".php", ".dart", ".razor",
    };

    private static readonly Regex BraceDeclaration = new(
        @"^ {0,8}(\[[^\]]*\]\s*)?(public|private|protected|internal|static|export|abstract|sealed|partial|async|override|virtual|class|interface|struct|enum|record|namespace|function|fun|func|fn|impl|trait|type|module|object|def)\b",
        RegexOptions.Compiled);

    /// <summary>Where each declaration starts: a heuristic outline for windowed reads.</summary>
    public List<string> Outline(string path)
    {
        string ext = Path.GetExtension(path);
        var entries = new List<string>();
        bool fence = false;
        for (int i = 0; i < Lines.Count; i++)
        {
            string line = Lines[i];
            bool hit = ext.ToLowerInvariant() switch
            {
                ".py" => Regex.IsMatch(line, @"^\s*(async\s+def|def|class)\s"),
                ".md" => !fence && Regex.IsMatch(line, "^#{1,4} "),
                _ when BraceLanguages.Contains(ext) => BraceDeclaration.IsMatch(line) && !line.TrimEnd().EndsWith(';'),
                _ => false,
            };
            if (ext.Equals(".md", StringComparison.OrdinalIgnoreCase) && line.TrimStart().StartsWith("```", StringComparison.Ordinal))
            {
                fence = !fence;
            }
            if (hit)
            {
                string text = line.Trim();
                entries.Add($"L{i + 1}: {(text.Length > 120 ? text[..120] + "…" : text)}");
            }
        }
        if (entries.Count > 80)
        {
            int more = entries.Count - 80;
            entries = entries.Take(80).Append($"(+{more} more not listed)").ToList();
        }
        return entries;
    }

    /// <summary>
    /// Why a brace-language file's brackets or quotes do not balance, or null
    /// when they do. Comments, strings and character literals are skipped.
    /// </summary>
    public static string? Imbalance(string path, string text)
    {
        if (!BraceLanguages.Contains(Path.GetExtension(path)) && !path.EndsWith(".json", StringComparison.OrdinalIgnoreCase) &&
            !path.EndsWith(".css", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }
        var stack = new Stack<(char Open, int Line)>();
        int line = 1;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (c == '\n')
            {
                line++;
                continue;
            }
            if (c == '/' && i + 1 < text.Length && text[i + 1] == '/')
            {
                while (i < text.Length && text[i] != '\n') i++;
                i--;
                continue;
            }
            if (c == '/' && i + 1 < text.Length && text[i + 1] == '*')
            {
                int end = text.IndexOf("*/", i + 2, StringComparison.Ordinal);
                if (end < 0) return $"an unterminated block comment from line {line}";
                line += text.AsSpan(i, end - i).Count('\n');
                i = end + 1;
                continue;
            }
            if (c == '"' || c == '\'')
            {
                bool verbatim = c == '"' && i > 0 && (text[i - 1] == '@' || (i > 1 && text[i - 1] == '$' && text[i - 2] == '@'));
                bool raw = c == '"' && i + 2 < text.Length && text[i + 1] == '"' && text[i + 2] == '"';
                if (raw)
                {
                    int quotes = 0;
                    while (i + quotes < text.Length && text[i + quotes] == '"') quotes++;
                    string fence = new('"', quotes);
                    int end = text.IndexOf(fence, i + quotes, StringComparison.Ordinal);
                    if (end < 0) return $"an unterminated raw string from line {line}";
                    line += text.AsSpan(i, end - i).Count('\n');
                    i = end + quotes - 1;
                    continue;
                }
                int start = line, j = i + 1;
                for (; j < text.Length; j++)
                {
                    if (text[j] == '\n')
                    {
                        if (!verbatim) return $"an unterminated {(c == '"' ? "string" : "character literal")} on line {start}";
                        line++;
                    }
                    if (!verbatim && text[j] == '\\') { j++; continue; }
                    if (text[j] == c)
                    {
                        if (verbatim && j + 1 < text.Length && text[j + 1] == c) { j++; continue; }
                        break;
                    }
                }
                if (j >= text.Length) return $"an unterminated {(c == '"' ? "string" : "character literal")} from line {start}";
                i = j;
                continue;
            }
            if (c is '(' or '[' or '{')
            {
                stack.Push((c, line));
            }
            else if (c is ')' or ']' or '}')
            {
                char want = c == ')' ? '(' : c == ']' ? '[' : '{';
                if (stack.Count == 0) return $"an unmatched '{c}' on line {line}";
                var (open, at) = stack.Pop();
                if (open != want) return $"'{open}' from line {at} closed by '{c}' on line {line}";
            }
        }
        if (stack.Count > 0)
        {
            var (open, at) = stack.Peek();
            return $"{stack.Count} unclosed bracket(s), the innermost '{open}' from line {at}";
        }
        return null;
    }
}
