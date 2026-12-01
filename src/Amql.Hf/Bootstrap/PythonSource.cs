using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Hf.Bootstrap;

/// <summary>One class or function of a Python file: where it is and what it names.</summary>
public sealed class PyBlock
{
    public required string Kind { get; init; }          // "class" or "def"
    public required string Name { get; init; }
    public required int StartLine { get; init; }        // 1-based, decorators included
    public required int EndLine { get; init; }          // 1-based, inclusive
    public required int Indent { get; init; }
    public IReadOnlyList<string> Bases { get; init; } = Array.Empty<string>();
    public List<PyBlock> Methods { get; } = new();

    /// <summary>The header statement on one line (<c>def f(a, b=1):</c>).</summary>
    public required string Header { get; init; }
}

/// <summary>An import of names from another module of the same package.</summary>
public sealed record PyImport(string Module, IReadOnlyList<string> Names);

/// <summary>
/// A Python source file read as text. Nothing here runs Python: the file is
/// lexed far enough to drop comments and docstrings, blank out string
/// literals that are prose, and find classes, functions, their parameters and the literal
/// values they default to.
/// <para>The file is untrusted. Comments and docstrings are the natural place
/// for prose addressed to a reader, so the code view carries neither; what is
/// left is code and short literals.</para>
/// </summary>
public sealed class PythonSource
{
    /// <summary>String literals longer than this, or with any white space, are shown as "…" in the code view.</summary>
    public const int MaxLiteral = 48;

    private readonly bool[] _startsStatement;

    public string File { get; }

    /// <summary>The file's lines as written.</summary>
    public string[] Lines { get; }

    /// <summary>Each line with comments, docstrings and long literals removed; empty when nothing is left.</summary>
    public string[] Code { get; }

    public IReadOnlyList<PyBlock> Blocks { get; }

    public IReadOnlyList<PyImport> Imports { get; }

    private PythonSource(string file, string[] lines, string[] code, bool[] starts)
    {
        File = file;
        Lines = lines;
        Code = code;
        _startsStatement = starts;
        Blocks = FindBlocks(0, lines.Length, -1);
        Imports = FindImports();
    }

    public static PythonSource Parse(string file, string text)
    {
        text = text.Replace("\r\n", "\n").Replace('\r', '\n');
        string[] lines = text.Split('\n');
        var code = new StringBuilder[lines.Length];
        for (int i = 0; i < code.Length; i++)
        {
            code[i] = new StringBuilder();
        }
        var starts = new bool[lines.Length];
        int line = 0, depth = 0;
        bool continued = false;       // the previous line ended in a backslash
        bool atLineStart = true;
        int n = text.Length;
        for (int i = 0; i < n;)
        {
            char c = text[i];
            if (atLineStart)
            {
                starts[line] = depth == 0 && !continued;
                continued = false;
                atLineStart = false;
            }
            if (c == '\n')
            {
                line++;
                atLineStart = true;
                i++;
                continue;
            }
            if (c == '#')
            {
                while (i < n && text[i] != '\n')
                {
                    i++;
                }
                continue;
            }
            if (c == '\\' && i + 1 < n && text[i + 1] == '\n')
            {
                continued = true;
                i++;
                continue;
            }
            if (c is '"' or '\'')
            {
                int startLine = line;
                bool triple = i + 2 < n && text[i + 1] == c && text[i + 2] == c;
                string held = code[line].ToString();
                string trimmed = held.TrimStart();
                bool prefixOnly = trimmed.Length <= 2 && trimmed.All(ch => "rRbBuUfF".Contains(ch));
                bool statementStart = starts[line] && depth == 0 && prefixOnly;
                bool raw = held.Length > 0 && TrailingPrefix(held).Contains('r', StringComparison.OrdinalIgnoreCase);
                int open = triple ? 3 : 1;
                int j = i + open;
                var content = new StringBuilder();
                while (j < n)
                {
                    if (text[j] == '\\' && !raw && j + 1 < n)
                    {
                        content.Append(text[j]).Append(text[j + 1]);
                        if (text[j + 1] == '\n')
                        {
                            line++;
                        }
                        j += 2;
                        continue;
                    }
                    if (text[j] == '\\' && raw && j + 1 < n && text[j + 1] == c)
                    {
                        content.Append(text[j]).Append(text[j + 1]);
                        j += 2;
                        continue;
                    }
                    if (triple ? j + 2 < n && text[j] == c && text[j + 1] == c && text[j + 2] == c : text[j] == c)
                    {
                        break;
                    }
                    if (text[j] == '\n')
                    {
                        if (!triple)
                        {
                            break;   // an unterminated literal ends with its line
                        }
                        line++;
                    }
                    content.Append(text[j]);
                    j++;
                }
                bool closed = j < n && text[j] == c;
                int after = closed ? j + open : j;
                int k = after;
                while (k < n && text[k] is ' ' or '\t')
                {
                    k++;
                }
                bool alone = k >= n || text[k] is '\n' or '#';
                if (statementStart && alone)
                {
                    // A statement that is only a string: a docstring. Dropped whole.
                    code[startLine].Clear();
                    starts[startLine] = false;
                }
                else
                {
                    // A literal that is a name or a value is kept; one with spaces in
                    // it is a message to a person, and no part of it is passed on.
                    string shown = content.ToString();
                    if (shown.Length > MaxLiteral || shown.Any(char.IsWhiteSpace))
                    {
                        shown = "…";
                    }
                    code[startLine].Append(c).Append(shown).Append(c);
                }
                i = after;
                continue;
            }
            if (c is '(' or '[' or '{')
            {
                depth++;
            }
            else if (c is ')' or ']' or '}')
            {
                depth = Math.Max(0, depth - 1);
            }
            code[line].Append(c);
            i++;
        }
        var view = new string[lines.Length];
        for (int i = 0; i < lines.Length; i++)
        {
            string s = code[i].ToString().TrimEnd();
            view[i] = s.Trim().Length == 0 ? string.Empty : s.Replace("\t", "    ");
            if (view[i].Length == 0)
            {
                starts[i] = false;
            }
        }
        return new PythonSource(file, lines, view, starts);
    }

    private static string TrailingPrefix(string held)
    {
        int end = held.Length, start = end;
        while (start > 0 && char.IsLetter(held[start - 1]))
        {
            start--;
        }
        string word = held[start..end];
        return word.Length <= 2 && (start == 0 || !(char.IsLetterOrDigit(held[start - 1]) || held[start - 1] == '_')) ? word : string.Empty;
    }

    private static int IndentOf(string code) => code.Length - code.TrimStart().Length;

    /// <summary>The whole statement that starts on <paramref name="line"/> (0-based), on one line.</summary>
    public string Statement(int line)
    {
        var sb = new StringBuilder(Code[line].Trim());
        for (int i = line + 1; i < Code.Length && !_startsStatement[i]; i++)
        {
            if (Code[i].Length > 0)
            {
                sb.Append(' ').Append(Code[i].Trim());
            }
        }
        return sb.ToString();
    }

    private static readonly Regex ClassHeader = new(@"^class\s+([A-Za-z_]\w*)\s*(?:\((.*)\))?\s*:", RegexOptions.Compiled);
    private static readonly Regex DefHeader = new(@"^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", RegexOptions.Compiled);

    private List<PyBlock> FindBlocks(int from, int to, int parentIndent)
    {
        var blocks = new List<PyBlock>();
        int bodyIndent = -1;
        int decorators = -1;
        for (int i = from; i < to; i++)
        {
            if (!_startsStatement[i])
            {
                continue;
            }
            int indent = IndentOf(Code[i]);
            if (indent <= parentIndent)
            {
                break;
            }
            if (bodyIndent < 0)
            {
                bodyIndent = indent;
            }
            if (indent != bodyIndent)
            {
                continue;
            }
            string trimmed = Code[i].TrimStart();
            if (trimmed.StartsWith('@'))
            {
                decorators = decorators < 0 ? i : decorators;
                continue;
            }
            string statement = Statement(i);
            var cls = ClassHeader.Match(statement);
            var def = cls.Success ? Match.Empty : DefHeader.Match(statement);
            if (!cls.Success && !def.Success)
            {
                decorators = -1;
                continue;
            }
            int end = i;
            for (int j = i + 1; j < to; j++)
            {
                if (_startsStatement[j] && IndentOf(Code[j]) <= indent)
                {
                    break;
                }
                if (Code[j].Length > 0)
                {
                    end = j;
                }
            }
            var block = new PyBlock
            {
                Kind = cls.Success ? "class" : "def",
                Name = (cls.Success ? cls : def).Groups[1].Value,
                StartLine = (decorators >= 0 ? decorators : i) + 1,
                EndLine = end + 1,
                Indent = indent,
                Header = statement,
                Bases = cls.Success && cls.Groups[2].Success
                    ? SplitTopLevel(cls.Groups[2].Value).Select(b => b.Trim()).Where(b => b.Length > 0 && !b.Contains('=')).ToList()
                    : Array.Empty<string>(),
            };
            if (cls.Success)
            {
                block.Methods.AddRange(FindBlocks(i + 1, end + 1, indent).Where(b => b.Kind == "def"));
            }
            blocks.Add(block);
            decorators = -1;
            i = end;
        }
        return blocks;
    }

    private List<PyImport> FindImports()
    {
        var imports = new List<PyImport>();
        var pattern = new Regex(@"^from\s+(\.+[\w.]*)\s+import\s+(.+)$");
        for (int i = 0; i < Code.Length; i++)
        {
            if (!_startsStatement[i] || !Code[i].TrimStart().StartsWith("from ", StringComparison.Ordinal))
            {
                continue;
            }
            var m = pattern.Match(Statement(i));
            if (!m.Success)
            {
                continue;
            }
            var names = m.Groups[2].Value.Trim('(', ')', ' ').Split(',')
                .Select(s => s.Trim().Split(' ')[0]).Where(s => Regex.IsMatch(s, @"^[A-Za-z_]\w*$")).ToList();
            imports.Add(new PyImport(m.Groups[1].Value, names));
        }
        return imports;
    }

    public PyBlock? Class(string name) => Blocks.FirstOrDefault(b => b.Kind == "class" && b.Name == name);

    private static readonly Regex Plumbing = new(@"^\s*(_[a-z_]+|base_model_[a-z_]+|main_input_name|supports_gradient_checkpointing|input_modalities|output_modalities)\s*(:[^=]+)?=", RegexOptions.Compiled);

    /// <summary>The code lines of a block, as (1-based line, text), methods named in <paramref name="skipMethods"/> left out.</summary>
    public IEnumerable<(int Line, string Text)> CodeOf(PyBlock block, IReadOnlySet<string>? skipMethods = null)
    {
        bool plumbing = false;
        for (int line = block.StartLine; line <= block.EndLine; line++)
        {
            if (Code[line - 1].Length == 0)
            {
                continue;
            }
            if (skipMethods is not null && block.Methods.Any(m => skipMethods.Contains(m.Name) && line >= m.StartLine && line <= m.EndLine))
            {
                continue;
            }
            if (skipMethods is not null && _startsStatement[line - 1])
            {
                // Class attributes that tell the library how to load, split or tie a model
                // (_tied_weights_keys, _no_split_modules, base_model_tp_plan) compute nothing.
                plumbing = Plumbing.IsMatch(Code[line - 1]);
            }
            if (plumbing && skipMethods is not null)
            {
                continue;
            }
            yield return (line, Code[line - 1]);
        }
    }

    /// <summary>Identifiers a block's code mentions.</summary>
    public HashSet<string> Identifiers(PyBlock block, IReadOnlySet<string>? skipMethods = null)
    {
        var found = new HashSet<string>(StringComparer.Ordinal);
        foreach (var (_, text) in CodeOf(block, skipMethods))
        {
            foreach (Match m in Regex.Matches(StripLiterals(text), @"[A-Za-z_]\w*"))
            {
                found.Add(m.Value);
            }
        }
        return found;
    }

    private static string StripLiterals(string code) => Regex.Replace(code, "\"[^\"]*\"|'[^']*'", "\"\"");

    /// <summary>
    /// The literal values a class states for its attributes: class-level
    /// assignments (<c>hidden_size: int = 3072</c>) and the defaults of its
    /// <c>__init__</c> parameters. Anything that is not a plain literal is left out.
    /// </summary>
    public Dictionary<string, JsonNode?> Defaults(PyBlock cls)
    {
        var values = new Dictionary<string, JsonNode?>(StringComparer.Ordinal);
        var init = cls.Methods.FirstOrDefault(m => m.Name == "__init__");
        if (init is not null)
        {
            foreach (var (name, value) in Parameters(init))
            {
                if (value is not null && TryLiteral(value, out var literal))
                {
                    values[name] = literal;
                }
            }
        }
        var assignment = new Regex(@"^([A-Za-z_]\w*)\s*(?::[^=]+)?=\s*(.+)$");
        int bodyIndent = -1;
        for (int i = cls.StartLine; i < cls.EndLine; i++)
        {
            if (!_startsStatement[i])
            {
                continue;
            }
            int indent = IndentOf(Code[i]);
            if (indent <= cls.Indent)
            {
                continue;   // a decorator or the header
            }
            bodyIndent = bodyIndent < 0 ? indent : bodyIndent;
            if (indent != bodyIndent)
            {
                continue;
            }
            var m = assignment.Match(Statement(i));
            if (m.Success && TryLiteral(m.Groups[2].Value, out var literal))
            {
                values[m.Groups[1].Value] = literal;
            }
        }
        return values;
    }

    /// <summary>A function's parameters with the text of each default (null when it has none).</summary>
    public static List<(string Name, string? Default)> Parameters(PyBlock def)
    {
        var result = new List<(string, string?)>();
        int open = def.Header.IndexOf('(');
        int close = MatchingClose(def.Header, open);
        if (open < 0 || close < 0)
        {
            return result;
        }
        foreach (var raw in SplitTopLevel(def.Header[(open + 1)..close]))
        {
            string p = raw.Trim();
            if (p.Length == 0 || p.StartsWith('*') || p == "/" || p == "self" || p == "cls")
            {
                continue;
            }
            int eq = TopLevelIndex(p, '=');
            string left = eq < 0 ? p : p[..eq];
            int colon = TopLevelIndex(left, ':');
            string name = (colon < 0 ? left : left[..colon]).Trim();
            if (Regex.IsMatch(name, @"^[A-Za-z_]\w*$"))
            {
                result.Add((name, eq < 0 ? null : p[(eq + 1)..].Trim()));
            }
        }
        return result;
    }

    private static int MatchingClose(string s, int open)
    {
        if (open < 0)
        {
            return -1;
        }
        int depth = 0;
        char quote = '\0';
        for (int i = open; i < s.Length; i++)
        {
            char c = s[i];
            if (quote != '\0')
            {
                quote = c == quote ? '\0' : quote;
            }
            else if (c is '"' or '\'')
            {
                quote = c;
            }
            else if (c is '(' or '[' or '{')
            {
                depth++;
            }
            else if (c is ')' or ']' or '}' && --depth == 0)
            {
                return i;
            }
        }
        return -1;
    }

    private static int TopLevelIndex(string s, char target)
    {
        int depth = 0;
        char quote = '\0';
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (quote != '\0')
            {
                quote = c == quote ? '\0' : quote;
            }
            else if (c is '"' or '\'')
            {
                quote = c;
            }
            else if (c is '(' or '[' or '{')
            {
                depth++;
            }
            else if (c is ')' or ']' or '}')
            {
                depth--;
            }
            else if (c == target && depth == 0 && !(target == '=' && (i + 1 < s.Length && s[i + 1] == '=' || i > 0 && s[i - 1] is '=' or '!' or '<' or '>')))
            {
                return i;
            }
        }
        return -1;
    }

    internal static List<string> SplitTopLevel(string s)
    {
        var parts = new List<string>();
        int depth = 0, start = 0;
        char quote = '\0';
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (quote != '\0')
            {
                quote = c == quote ? '\0' : quote;
            }
            else if (c is '"' or '\'')
            {
                quote = c;
            }
            else if (c is '(' or '[' or '{')
            {
                depth++;
            }
            else if (c is ')' or ']' or '}')
            {
                depth--;
            }
            else if (c == ',' && depth == 0)
            {
                parts.Add(s[start..i]);
                start = i + 1;
            }
        }
        parts.Add(s[start..]);
        return parts;
    }

    /// <summary>A Python literal as JSON: numbers, booleans, None, short strings, and lists or tuples of those.</summary>
    public static bool TryLiteral(string text, out JsonNode? value)
    {
        value = null;
        text = text.Trim();
        switch (text)
        {
            case "None":
                return true;
            case "True":
                value = JsonValue.Create(true);
                return true;
            case "False":
                value = JsonValue.Create(false);
                return true;
        }
        if (text.Length >= 2 && text[0] is '"' or '\'' && text[^1] == text[0] && text.IndexOf(text[0], 1) == text.Length - 1)
        {
            string inner = text[1..^1];
            if (inner.Contains('…') || inner.Contains('\\'))
            {
                return false;   // clipped or escaped: not a value to rely on
            }
            value = JsonValue.Create(inner);
            return true;
        }
        string number = text.Replace("_", string.Empty);
        if (Regex.IsMatch(number, @"^[+-]?\d+$") && long.TryParse(number, NumberStyles.Integer, CultureInfo.InvariantCulture, out long whole))
        {
            value = JsonValue.Create(whole);
            return true;
        }
        if (Regex.IsMatch(number, @"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$") &&
            double.TryParse(number, NumberStyles.Float, CultureInfo.InvariantCulture, out double real) && double.IsFinite(real))
        {
            value = JsonValue.Create(real);
            return true;
        }
        if (text.Length >= 2 && (text[0] == '[' && text[^1] == ']' || text[0] == '(' && text[^1] == ')'))
        {
            var array = new JsonArray();
            foreach (var part in SplitTopLevel(text[1..^1]))
            {
                if (part.Trim().Length == 0)
                {
                    continue;
                }
                if (!TryLiteral(part, out var item))
                {
                    return false;
                }
                array.Add(item);
            }
            value = array;
            return true;
        }
        return false;
    }
}
