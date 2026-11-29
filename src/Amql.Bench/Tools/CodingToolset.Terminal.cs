using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Bench.Sandbox;

namespace Amql.Bench.Tools;

/// <summary>
/// <c>run_terminal</c>: a small POSIX-style shell over the virtual file system.
/// It parses pipes, redirection and command lists, and runs a fixed set of
/// commands written here (file utilities, grep, find, sed -n, git status/diff
/// against the starting tree, dotnet build/test on the in-memory compiler).
/// There is no way out to a real program.
/// </summary>
public sealed partial class CodingToolset
{
    private const int StreamCap = 30_000;

    private static readonly string[] TerminalCommands =
    [
        "pwd", "cd", "ls", "cat", "head", "tail", "wc", "grep", "find", "echo", "mkdir", "rm", "mv", "cp", "touch", "diff", "sed", "git",
        "dotnet", "true", "false", "which",
    ];

    private sealed record Output(string Out, string Err, int Code);

    private ToolResult RunTerminal(Args a, string callId)
    {
        string command = a.Str("command", "cmd", "script") ?? throw new ArgumentException("Required parameter 'command' was not provided.");
        var clock = Stopwatch.StartNew();
        Output result;
        try
        {
            result = RunCommandLine(command, callId);
        }
        catch (ShellError e)
        {
            result = new Output("", e.Message + "\n", 2);
        }
        var data = new JsonObject
        {
            ["success"] = result.Code == 0,
            ["exitCode"] = result.Code,
            ["standardOutput"] = Cap(result.Out),
            ["standardError"] = Cap(result.Err),
            ["command"] = command,
            ["workingDirectory"] = Files.Display(Cwd),
            ["durationMs"] = (int)clock.Elapsed.TotalMilliseconds,
            ["correlation_id"] = callId,
        };
        return result.Code == 0
            ? Outcome(true, data, null)
            : Outcome(false, data, null, code: "non_zero_exit", errorMessage: $"The command exited with code {result.Code}.");
    }

    private static string Cap(string text) => text.Length <= StreamCap ? text
        : text[..10_000] + $"\n... [{text.Length - 30_000} characters omitted — output truncated; re-run with narrower arguments or redirect to a file to see everything] ...\n" +
          text[^20_000..];

    private sealed class ShellError(string message) : Exception(message);

    // ---- parsing ------------------------------------------------------------------------

    private enum TokenKind { Word, Pipe, And, Or, Semi, Out, Append, ErrToOut, ErrNull }

    private sealed record Token(TokenKind Kind, string Text);

    private static List<Token> Tokenise(string line)
    {
        var tokens = new List<Token>();
        var word = new StringBuilder();
        bool inWord = false;
        void Flush()
        {
            if (inWord) tokens.Add(new Token(TokenKind.Word, word.ToString()));
            word.Clear();
            inWord = false;
        }
        for (int i = 0; i < line.Length; i++)
        {
            char c = line[i];
            if (c == '\'')
            {
                int end = line.IndexOf('\'', i + 1);
                if (end < 0) throw new ShellError("bash: unexpected EOF while looking for matching `''");
                word.Append(line, i + 1, end - i - 1);
                inWord = true;
                i = end;
            }
            else if (c == '"')
            {
                int j = i + 1;
                for (; j < line.Length && line[j] != '"'; j++)
                {
                    if (line[j] == '\\' && j + 1 < line.Length && line[j + 1] is '"' or '\\' or '$' or '`') j++;
                    word.Append(line[j]);
                }
                if (j >= line.Length) throw new ShellError("bash: unexpected EOF while looking for matching `\"'");
                inWord = true;
                i = j;
            }
            else if (c == '\\' && i + 1 < line.Length)
            {
                word.Append(line[++i]);
                inWord = true;
            }
            else if (char.IsWhiteSpace(c))
            {
                Flush();
            }
            else if (c == '2' && !inWord && line.AsSpan(i).StartsWith("2>&1"))
            {
                Flush(); tokens.Add(new Token(TokenKind.ErrToOut, "2>&1")); i += 3;
            }
            else if (c == '2' && !inWord && line.AsSpan(i).StartsWith("2>"))
            {
                Flush();
                int j = i + 2;
                while (j < line.Length && line[j] == ' ') j++;
                int k = j;
                while (k < line.Length && !char.IsWhiteSpace(line[k])) k++;
                tokens.Add(new Token(TokenKind.ErrNull, line[j..k]));
                i = k - 1;
            }
            else if (c == '|' && i + 1 < line.Length && line[i + 1] == '|') { Flush(); tokens.Add(new Token(TokenKind.Or, "||")); i++; }
            else if (c == '|') { Flush(); tokens.Add(new Token(TokenKind.Pipe, "|")); }
            else if (c == '&' && i + 1 < line.Length && line[i + 1] == '&') { Flush(); tokens.Add(new Token(TokenKind.And, "&&")); i++; }
            else if (c == ';' || c == '\n') { Flush(); tokens.Add(new Token(TokenKind.Semi, ";")); }
            else if (c == '>' && i + 1 < line.Length && line[i + 1] == '>') { Flush(); tokens.Add(new Token(TokenKind.Append, ">>")); i++; }
            else if (c == '>') { Flush(); tokens.Add(new Token(TokenKind.Out, ">")); }
            else if (c == '<') { throw new ShellError("bash: input redirection (<) is not supported in this terminal; pass the file as an argument"); }
            else if (c == '$' && i + 1 < line.Length && line[i + 1] == '(') { throw new ShellError("bash: command substitution is not supported in this terminal"); }
            else if (c == '`') { throw new ShellError("bash: command substitution is not supported in this terminal"); }
            else { word.Append(c); inWord = true; }
        }
        Flush();
        return tokens;
    }

    private Output RunCommandLine(string line, string callId)
    {
        var tokens = Tokenise(line);
        var all = new StringBuilder();
        var errors = new StringBuilder();
        int code = 0;
        int i = 0;
        TokenKind connector = TokenKind.Semi;
        while (i < tokens.Count)
        {
            // One pipeline: commands separated by '|', up to && / || / ;.
            var pipeline = new List<List<string>> { new() };
            string? redirect = null;
            bool append = false, errToOut = false;
            for (; i < tokens.Count && tokens[i].Kind is not (TokenKind.And or TokenKind.Or or TokenKind.Semi); i++)
            {
                var t = tokens[i];
                switch (t.Kind)
                {
                    case TokenKind.Word: pipeline[^1].Add(t.Text); break;
                    case TokenKind.Pipe: pipeline.Add([]); break;
                    case TokenKind.ErrToOut: errToOut = true; break;
                    case TokenKind.ErrNull: break;
                    case TokenKind.Out or TokenKind.Append:
                        append = t.Kind == TokenKind.Append;
                        if (i + 1 >= tokens.Count || tokens[i + 1].Kind != TokenKind.Word) throw new ShellError("bash: syntax error near unexpected token `newline'");
                        redirect = tokens[++i].Text;
                        break;
                }
            }
            bool run = connector switch { TokenKind.And => code == 0, TokenKind.Or => code != 0, _ => true };
            if (run && pipeline.Any(p => p.Count > 0))
            {
                string stdin = "";
                Output last = new("", "", 0);
                foreach (var argv in pipeline)
                {
                    if (argv.Count == 0) throw new ShellError("bash: syntax error near unexpected token `|'");
                    last = Execute(argv, stdin, callId);
                    errors.Append(last.Err);
                    stdin = errToOut ? last.Out + last.Err : last.Out;
                }
                string output = errToOut ? last.Out + last.Err : last.Out;
                code = last.Code;
                if (redirect is not null)
                {
                    if (redirect is "/dev/null" or "nul") { }
                    else if (Files.Resolve(redirect, Cwd) is not { } target)
                    {
                        errors.Append($"bash: {redirect}: Permission denied\n");
                        code = 1;
                    }
                    else
                    {
                        string before = append && Files.TryRead(target, out string existing) ? existing : "";
                        Files.Write(target, before + output);
                        Wrote();
                    }
                }
                else
                {
                    all.Append(output);
                }
            }
            if (i < tokens.Count)
            {
                connector = tokens[i].Kind;
                i++;
            }
        }
        return new Output(all.ToString(), errors.ToString(), code);
    }

    // ---- commands -----------------------------------------------------------------------

    private Output Execute(List<string> argv, string stdin, string callId)
    {
        string name = argv[0];
        var args = argv.Skip(1).ToList();
        try
        {
            return name switch
            {
                "pwd" => new Output(Files.Display(Cwd) + "\n", "", 0),
                "cd" => Cd(args),
                "ls" or "dir" => Ls(args),
                "cat" or "type" => Cat(args, stdin),
                "head" => HeadTail(args, stdin, head: true),
                "tail" => HeadTail(args, stdin, head: false),
                "wc" => Wc(args, stdin),
                "grep" or "rg" => Grep(args, stdin),
                "find" => Find(args),
                "echo" => new Output(args.FirstOrDefault() == "-n" ? string.Join(' ', args.Skip(1)) : string.Join(' ', args) + "\n", "", 0),
                "mkdir" => Mkdir(args),
                "rm" => Rm(args),
                "mv" => MvCp(args, move: true),
                "cp" => MvCp(args, move: false),
                "touch" => Touch(args),
                "diff" => DiffFiles(args),
                "sed" => Sed(args, stdin),
                "git" => Git(args),
                "dotnet" => Dotnet(args, callId),
                "true" => new Output("", "", 0),
                "false" => new Output("", "", 1),
                "which" or "command" => Which(args),
                _ => new Output("", $"bash: {name}: command not found (this sandboxed terminal has: {string.Join(", ", TerminalCommands)})\n", 127),
            };
        }
        catch (ShellError e)
        {
            return new Output("", $"{name}: {e.Message}\n", 1);
        }
    }

    private string PathArg(string given) =>
        Files.Resolve(given, Cwd) ?? throw new ShellError($"{given}: Permission denied (outside {Files.Root})");

    private static (HashSet<char> Set, List<string> Words) Flags(List<string> args, params string[] withValue)
    {
        var flags = new HashSet<char>();
        var rest = new List<string>();
        bool ended = false;
        for (int i = 0; i < args.Count; i++)
        {
            string a = args[i];
            if (!ended && a == "--") { ended = true; continue; }
            if (!ended && a.Length > 1 && a[0] == '-' && !char.IsDigit(a[1]) && !withValue.Contains(a))
            {
                if (a.StartsWith("--", StringComparison.Ordinal)) { flags.Add(char.ToUpperInvariant(a[2])); continue; }
                foreach (char c in a[1..]) flags.Add(c);
                continue;
            }
            rest.Add(a);
        }
        return (flags, rest);
    }

    private Output Which(List<string> args)
    {
        var names = args.Where(a => !a.StartsWith('-')).ToList();
        var found = names.Where(TerminalCommands.Contains).ToList();
        return new Output(string.Concat(found.Select(f => $"/usr/bin/{f}\n")), "", found.Count == names.Count ? 0 : 1);
    }

    private Output Cd(List<string> args)
    {
        string target = args.Count == 0 || args[0] == "~" ? "" : PathArg(args[0]);
        if (!Files.DirectoryExists(target)) throw new ShellError($"{args[0]}: No such file or directory");
        Cwd = target;
        return new Output("", "", 0);
    }

    private Output Ls(List<string> args)
    {
        var (flags, rest) = Flags(args);
        if (rest.Count == 0) rest.Add(".");
        var sb = new StringBuilder();
        var err = new StringBuilder();
        int code = 0;
        foreach (string given in rest)
        {
            string path = PathArg(given);
            if (Files.FileExists(path))
            {
                sb.Append(flags.Contains('l') ? $"-rw-r--r-- 1 user user {SizeOf(path),8} Jan  1 00:00 {given}\n" : given + "\n");
                continue;
            }
            if (!Files.DirectoryExists(path))
            {
                err.Append($"ls: cannot access '{given}': No such file or directory\n");
                code = 2;
                continue;
            }
            void List(string dir, string label)
            {
                if (rest.Count > 1 || flags.Contains('R')) sb.Append(label).Append(":\n");
                var children = Files.Children(dir).OrderBy(c => c.Name, StringComparer.Ordinal).ToList();
                foreach (var (name, isDir) in children)
                {
                    string child = dir.Length == 0 ? name : $"{dir}/{name}";
                    sb.Append(flags.Contains('l')
                        ? $"{(isDir ? "drwxr-xr-x" : "-rw-r--r--")} 1 user user {(isDir ? 4096 : SizeOf(child)),8} Jan  1 00:00 {name}\n"
                        : name + (isDir && flags.Contains('F') ? "/" : "") + "\n");
                }
                if (flags.Contains('R'))
                {
                    foreach (var (name, _) in children.Where(c => c.IsDirectory))
                    {
                        sb.Append('\n');
                        List(dir.Length == 0 ? name : $"{dir}/{name}", label == "." ? $"./{name}" : $"{label}/{name}");
                    }
                }
            }
            List(path, given);
        }
        return new Output(sb.ToString(), err.ToString(), code);
    }

    private string ReadArg(string given)
    {
        string path = PathArg(given);
        if (Files.TryRead(path, out string text)) return text;
        throw new ShellError(Files.DirectoryExists(path) ? $"{given}: Is a directory" : $"{given}: No such file or directory");
    }

    private Output Cat(List<string> args, string stdin)
    {
        var (flags, rest) = Flags(args);
        string text = rest.Count == 0 ? stdin : string.Concat(rest.Select(ReadArg));
        if (flags.Contains('n'))
        {
            var lines = text.TrimEnd('\n').Split('\n');
            text = string.Concat(lines.Select((l, i) => $"{i + 1,6}\t{l}\n"));
        }
        return new Output(text, "", 0);
    }

    private Output HeadTail(List<string> args, string stdin, bool head)
    {
        int n = 10;
        var files = new List<string>();
        for (int i = 0; i < args.Count; i++)
        {
            if (args[i] == "-n" && i + 1 < args.Count) n = int.Parse(args[++i].TrimStart('+'));
            else if (Regex.IsMatch(args[i], @"^-n?\d+$")) n = int.Parse(args[i].TrimStart('-', 'n'));
            else files.Add(args[i]);
        }
        string text = files.Count == 0 ? stdin : string.Concat(files.Select(ReadArg));
        var lines = text.EndsWith('\n') ? text[..^1].Split('\n') : text.Length == 0 ? [] : text.Split('\n');
        var picked = head ? lines.Take(n) : lines.Skip(Math.Max(0, lines.Length - n));
        return new Output(string.Concat(picked.Select(l => l + "\n")), "", 0);
    }

    private Output Wc(List<string> args, string stdin)
    {
        var (flags, rest) = Flags(args);
        var inputs = rest.Count == 0 ? [("", stdin)] : rest.Select(r => (r, ReadArg(r))).ToList();
        var sb = new StringBuilder();
        foreach (var (name, text) in inputs)
        {
            int lines = text.Count(c => c == '\n'), words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length, bytes = Encoding.UTF8.GetByteCount(text);
            var parts = new List<string>();
            if (flags.Count == 0 || flags.Contains('l')) parts.Add(lines.ToString());
            if (flags.Count == 0 || flags.Contains('w')) parts.Add(words.ToString());
            if (flags.Count == 0 || flags.Contains('c')) parts.Add(bytes.ToString());
            sb.Append(string.Join(' ', parts)).Append(name.Length > 0 ? " " + name : "").Append('\n');
        }
        return new Output(sb.ToString(), "", 0);
    }

    private Output Grep(List<string> args, string stdin)
    {
        var patterns = new List<string>();
        var include = new List<string>();
        var rest = new List<string>();
        var flags = new HashSet<char>();
        for (int i = 0; i < args.Count; i++)
        {
            string a = args[i];
            if (a == "-e" && i + 1 < args.Count) patterns.Add(args[++i]);
            else if (a.StartsWith("--include=", StringComparison.Ordinal)) include.Add(a["--include=".Length..]);
            else if (a is "--recursive") flags.Add('r');
            else if (a is "--ignore-case") flags.Add('i');
            else if (a is "--line-number") flags.Add('n');
            else if (a.StartsWith("--", StringComparison.Ordinal)) { }
            else if (a.Length > 1 && a[0] == '-' && rest.Count == 0 && patterns.Count == 0 || a.Length > 1 && a[0] == '-' && !a[1..].Any(char.IsDigit) && a.Length < 8 && rest.Count == 0)
                foreach (char c in a[1..]) flags.Add(c);
            else rest.Add(a);
        }
        if (patterns.Count == 0)
        {
            if (rest.Count == 0) throw new ShellError("usage: grep [OPTION]... PATTERNS [FILE]...");
            patterns.Add(rest[0]);
            rest.RemoveAt(0);
        }
        bool fixedText = flags.Contains('F');
        string source = string.Join('|', patterns.Select(p => fixedText ? Regex.Escape(p) : flags.Contains('E') ? p : BasicRegex(p)));
        if (flags.Contains('w')) source = $@"\b(?:{source})\b";
        var regex = new Regex(source, (flags.Contains('i') ? RegexOptions.IgnoreCase : RegexOptions.None) | RegexOptions.CultureInvariant, TimeSpan.FromSeconds(2));
        var inputs = new List<(string Name, string Text)>();
        bool recursive = flags.Contains('r') || flags.Contains('R');
        if (rest.Count == 0 && !recursive) inputs.Add(("(standard input)", stdin));
        else
        {
            if (rest.Count == 0) rest.Add(".");
            foreach (string r in rest)
            {
                string path = PathArg(r);
                if (Files.FileExists(path)) inputs.Add((r, Files.Read(path)));
                else if (Files.DirectoryExists(path) && recursive)
                {
                    var regexes = include.Select(GlobRegex).ToList();
                    foreach (string f in Files.FilesUnder(path).Where(f => regexes.Count == 0 || regexes.Any(g => g.IsMatch(f[(f.LastIndexOf('/') + 1)..]))))
                    {
                        string shown = r == "." ? Show(f) : (r.TrimEnd('/') + "/" + (path.Length == 0 ? f : f[(path.Length + 1)..]));
                        inputs.Add((shown, Files.Read(f)));
                    }
                }
                else if (Files.DirectoryExists(path)) return new Output("", $"grep: {r}: Is a directory\n", 2);
                else return new Output("", $"grep: {r}: No such file or directory\n", 2);
            }
        }
        bool many = inputs.Count > 1 || recursive;
        var sb = new StringBuilder();
        int total = 0;
        foreach (var (name, text) in inputs)
        {
            var lines = text.EndsWith('\n') ? text[..^1].Split('\n') : text.Split('\n');
            int count = 0;
            for (int i = 0; i < lines.Length; i++)
            {
                if (regex.IsMatch(lines[i]) == flags.Contains('v')) continue;
                count++;
                if (flags.Contains('l') || flags.Contains('c') || flags.Contains('q')) continue;
                sb.Append(many && !flags.Contains('h') ? name + ":" : "").Append(flags.Contains('n') ? $"{i + 1}:" : "").Append(lines[i]).Append('\n');
            }
            if (flags.Contains('l') && count > 0) sb.Append(name).Append('\n');
            if (flags.Contains('c')) sb.Append(many ? name + ":" : "").Append(count).Append('\n');
            total += count;
        }
        return new Output(flags.Contains('q') ? "" : sb.ToString(), "", total > 0 ? 0 : 1);
    }

    /// <summary>POSIX basic regex to .NET: \| \( \) \{ \} \+ \? are the operators, bare ones are literal.</summary>
    private static string BasicRegex(string p)
    {
        var sb = new StringBuilder();
        for (int i = 0; i < p.Length; i++)
        {
            if (p[i] == '\\' && i + 1 < p.Length && "|(){}+?".Contains(p[i + 1])) { sb.Append(p[++i]); }
            else if ("|(){}+?".Contains(p[i])) sb.Append('\\').Append(p[i]);
            else if (p[i] == '\\' && i + 1 < p.Length) { sb.Append(p[i]).Append(p[++i]); }
            else sb.Append(p[i]);
        }
        return sb.ToString();
    }

    private Output Find(List<string> args)
    {
        string start = args.Count > 0 && !args[0].StartsWith('-') ? args[0] : ".";
        var rest = args.Count > 0 && !args[0].StartsWith('-') ? args.Skip(1).ToList() : args;
        Regex? name = null, path = null;
        char? type = null;
        int maxDepth = int.MaxValue;
        for (int i = 0; i < rest.Count; i++)
        {
            switch (rest[i])
            {
                case "-name" when i + 1 < rest.Count: name = GlobRegexCase(rest[++i], true); break;
                case "-iname" when i + 1 < rest.Count: name = GlobRegexCase(rest[++i], false); break;
                case "-path" when i + 1 < rest.Count: path = new Regex("^" + Regex.Escape(rest[++i]).Replace(@"\*", ".*").Replace(@"\?", ".") + "$"); break;
                case "-type" when i + 1 < rest.Count: type = rest[++i][0]; break;
                case "-maxdepth" when i + 1 < rest.Count: maxDepth = int.Parse(rest[++i]); break;
                case "-print": break;
                default: throw new ShellError($"unknown predicate `{rest[i]}' (this find knows -name, -iname, -path, -type, -maxdepth)");
            }
        }
        string root = PathArg(start);
        if (!Files.DirectoryExists(root)) throw new ShellError($"'{start}': No such file or directory");
        var sb = new StringBuilder();
        string prefix = start.TrimEnd('/');
        string Shown(string rel) => rel == root ? start : prefix + "/" + (root.Length == 0 ? rel : rel[(root.Length + 1)..]);
        int Depth(string rel) => rel == root ? 0 : (root.Length == 0 ? rel : rel[(root.Length + 1)..]).Count(c => c == '/') + 1;
        var entries = new List<(string Rel, bool Dir)> { (root, true) };
        entries.AddRange(Files.Directories.Where(d => root.Length == 0 || d.StartsWith(root + "/", StringComparison.Ordinal)).Select(d => (d, true)));
        entries.AddRange(Files.FilesUnder(root).Select(f => (f, false)));
        foreach (var (rel, dir) in entries.OrderBy(e => e.Rel, StringComparer.Ordinal))
        {
            if (Depth(rel) > maxDepth) continue;
            if (type == 'f' && dir || type == 'd' && !dir) continue;
            string leaf = rel == root ? start : rel[(rel.LastIndexOf('/') + 1)..];
            if (name is not null && !name.IsMatch(leaf)) continue;
            if (path is not null && !path.IsMatch(Shown(rel))) continue;
            sb.Append(Shown(rel)).Append('\n');
        }
        return new Output(sb.ToString(), "", 0);
    }

    private static Regex GlobRegexCase(string pattern, bool caseSensitive) =>
        new("^" + Regex.Escape(pattern).Replace(@"\*", ".*").Replace(@"\?", ".") + "$", caseSensitive ? RegexOptions.None : RegexOptions.IgnoreCase);

    private Output Mkdir(List<string> args)
    {
        var (flags, rest) = Flags(args);
        foreach (string r in rest)
        {
            string p = PathArg(r);
            if (Files.FileExists(p)) throw new ShellError($"cannot create directory '{r}': File exists");
            if (Files.DirectoryExists(p) && !flags.Contains('p')) throw new ShellError($"cannot create directory '{r}': File exists");
            Files.CreateDirectory(p);
        }
        return new Output("", "", 0);
    }

    private Output Rm(List<string> args)
    {
        var (flags, rest) = Flags(args);
        foreach (string r in rest)
        {
            string p = PathArg(r);
            if (p.Length == 0) throw new ShellError("refusing to remove the workspace root");
            if (Files.FileExists(p)) { Files.Delete(p); Wrote(); continue; }
            if (Files.DirectoryExists(p))
            {
                if (!flags.Contains('r') && !flags.Contains('R')) throw new ShellError($"cannot remove '{r}': Is a directory");
                foreach (string f in Files.FilesUnder(p).ToList()) Files.Delete(f);
                Wrote();
                continue;
            }
            if (!flags.Contains('f')) throw new ShellError($"cannot remove '{r}': No such file or directory");
        }
        return new Output("", "", 0);
    }

    private Output MvCp(List<string> args, bool move)
    {
        var (_, rest) = Flags(args);
        if (rest.Count != 2) throw new ShellError("this terminal's mv/cp take exactly a source and a destination");
        string from = PathArg(rest[0]), to = PathArg(rest[1]);
        if (Files.DirectoryExists(to) && !Files.FileExists(to) && Files.FileExists(from))
        {
            to = (to.Length == 0 ? "" : to + "/") + from[(from.LastIndexOf('/') + 1)..];
        }
        if (Files.FileExists(from))
        {
            Files.Write(to, Files.Read(from));
            if (move) Files.Delete(from);
        }
        else if (Files.DirectoryExists(from))
        {
            foreach (string f in Files.FilesUnder(from).ToList())
            {
                Files.Write(to + f[from.Length..], Files.Read(f));
                if (move) Files.Delete(f);
            }
        }
        else throw new ShellError($"cannot stat '{rest[0]}': No such file or directory");
        Wrote();
        return new Output("", "", 0);
    }

    private Output Touch(List<string> args)
    {
        foreach (string r in Flags(args).Words)
        {
            string p = PathArg(r);
            if (!Files.FileExists(p)) { Files.Write(p, ""); Wrote(); }
        }
        return new Output("", "", 0);
    }

    private Output DiffFiles(List<string> args)
    {
        var (_, rest) = Flags(args);
        if (rest.Count != 2) throw new ShellError("usage: diff FILE1 FILE2");
        string a = ReadArg(rest[0]), b = ReadArg(rest[1]);
        string diff = UnifiedDiff(rest[0], rest[1], a, b);
        return new Output(diff, "", diff.Length == 0 ? 0 : 1);
    }

    private Output Sed(List<string> args, string stdin)
    {
        var (flags, rest) = Flags(args);
        if (!flags.Contains('n') || rest.Count == 0) throw new ShellError("this terminal's sed only prints line ranges: sed -n 'START,ENDp' FILE (use edit_file to change files)");
        var m = Regex.Match(rest[0], @"^(\d+)(?:,(\d+|\$))?p$");
        if (!m.Success) throw new ShellError("this terminal's sed only prints line ranges: sed -n 'START,ENDp' FILE");
        string text = rest.Count > 1 ? string.Concat(rest.Skip(1).Select(ReadArg)) : stdin;
        var lines = text.EndsWith('\n') ? text[..^1].Split('\n') : text.Split('\n');
        int from = int.Parse(m.Groups[1].Value);
        int to = !m.Groups[2].Success ? from : m.Groups[2].Value == "$" ? lines.Length : int.Parse(m.Groups[2].Value);
        return new Output(string.Concat(lines.Skip(from - 1).Take(Math.Max(0, to - from + 1)).Select(l => l + "\n")), "", 0);
    }

    private Output Git(List<string> args)
    {
        string sub = args.FirstOrDefault() ?? "";
        var (changed, deleted) = Files.Diff(_original);
        switch (sub)
        {
            case "status":
            {
                if (changed.Count == 0 && deleted.Count == 0) return new Output("On branch main\nnothing to commit, working tree clean\n", "", 0);
                var sb = new StringBuilder("On branch main\nChanges not staged for commit:\n");
                foreach (string f in changed.Where(_original.FileExists)) sb.Append($"\tmodified:   {Show(f)}\n");
                foreach (string f in deleted) sb.Append($"\tdeleted:    {Show(f)}\n");
                var added = changed.Where(f => !_original.FileExists(f)).ToList();
                if (added.Count > 0)
                {
                    sb.Append("\nUntracked files:\n");
                    foreach (string f in added) sb.Append($"\t{Show(f)}\n");
                }
                return new Output(sb.ToString(), "", 0);
            }
            case "diff":
            {
                var only = args.Skip(1).Where(x => !x.StartsWith('-')).Select(PathArg).ToList();
                bool stat = args.Contains("--stat");
                var sb = new StringBuilder();
                foreach (string f in changed.Where(_original.FileExists).Concat(deleted).Order(StringComparer.Ordinal))
                {
                    if (only.Count > 0 && !only.Any(o => f == o || o.Length == 0 || f.StartsWith(o + "/", StringComparison.Ordinal))) continue;
                    string before = _original.Read(f);
                    string after = Files.TryRead(f, out string now) ? now : "";
                    string d = UnifiedDiff("a/" + f, "b/" + f, before, after);
                    if (stat)
                    {
                        int plus = d.Split('\n').Count(l => l.StartsWith('+') && !l.StartsWith("+++")), minus = d.Split('\n').Count(l => l.StartsWith('-') && !l.StartsWith("---"));
                        sb.Append($" {f} | {plus + minus} {new string('+', Math.Min(plus, 40))}{new string('-', Math.Min(minus, 40))}\n");
                    }
                    else
                    {
                        sb.Append($"diff --git a/{f} b/{f}\n").Append(d);
                    }
                }
                return new Output(sb.ToString(), "", 0);
            }
            case "log":
                return new Output("commit 0000000000000000000000000000000000000001 (HEAD -> main)\nAuthor: benchmark\n\n    The task's starting point\n", "", 0);
            default:
                return new Output("", $"git: '{sub}' is not available in this terminal (status, diff and log are)\n", 1);
        }
    }

    private Output Dotnet(List<string> args, string callId)
    {
        string sub = args.FirstOrDefault() ?? "";
        switch (sub)
        {
            case "build":
            {
                var build = CSharpSandbox.Build(Files);
                RecordTerminalRun(callId, build.Succeeded, false, false);
                var sb = new StringBuilder($"  Determining projects to restore...\n  {ProjectName} -> /repo/bin/Debug/net11.0/{ProjectName}.dll\n");
                foreach (var w in build.Warnings) sb.Append(w).Append('\n');
                foreach (var e in build.Errors) sb.Append(e).Append('\n');
                sb.Append(build.Succeeded ? "\nBuild succeeded.\n" : "\nBuild FAILED.\n")
                  .Append($"    {build.Warnings.Count} Warning(s)\n    {build.Errors.Count} Error(s)\n");
                return new Output(sb.ToString(), "", build.Succeeded ? 0 : 1);
            }
            case "test":
            {
                string? filter = null;
                for (int i = 1; i < args.Count; i++)
                {
                    if (args[i] is "--filter" && i + 1 < args.Count) filter = args[++i];
                    else if (args[i].StartsWith("--filter=", StringComparison.Ordinal)) filter = args[i]["--filter=".Length..];
                }
                var clock = Stopwatch.StartNew();
                var run = CSharpSandbox.RunTests(Files, filter, Limits);
                bool passed = run.Build.Succeeded && run.Failed == 0 && run.Results.Count > 0;
                RecordTerminalRun(callId, passed, string.IsNullOrWhiteSpace(filter), true);
                if (!run.Build.Succeeded)
                {
                    var sb = new StringBuilder();
                    foreach (var e in run.Build.Errors) sb.Append(e).Append('\n');
                    sb.Append($"\nBuild FAILED.\n    {run.Build.Errors.Count} Error(s)\n");
                    return new Output(sb.ToString(), "", 1);
                }
                string tail = ConsoleTail(run, clock.Elapsed.TotalMilliseconds);
                if (run.Results.Count == 0) tail = $"No test matches the given testcase filter `{filter}`\n";
                return new Output($"Test run for /repo/bin/Debug/net11.0/{ProjectName}.dll (.NETCoreApp,Version=v11.0)\n" + tail + "\n", "",
                    run.Failed > 0 || run.Results.Count == 0 ? 1 : 0);
            }
            case "--version":
                return new Output("11.0.100\n", "", 0);
            default:
                return new Output("", $"dotnet {sub}: not available in this terminal (build and test are)\n", 1);
        }
    }

    /// <summary>A unified diff of two texts, three lines of context.</summary>
    internal static string UnifiedDiff(string fromName, string toName, string a, string b)
    {
        if (a == b) return "";
        var x = a.Length == 0 ? [] : a.TrimEnd('\n').Split('\n');
        var y = b.Length == 0 ? [] : b.TrimEnd('\n').Split('\n');
        // Common prefix and suffix, then an LCS over what is left (bounded).
        int pre = 0;
        while (pre < x.Length && pre < y.Length && x[pre] == y[pre]) pre++;
        int suf = 0;
        while (suf < x.Length - pre && suf < y.Length - pre && x[^(suf + 1)] == y[^(suf + 1)]) suf++;
        var xs = x[pre..^suf];
        var ys = y[pre..^suf];
        var ops = new List<(char Op, string Line)>();
        if ((long)xs.Length * ys.Length <= 4_000_000)
        {
            var lcs = new int[xs.Length + 1, ys.Length + 1];
            for (int i = xs.Length - 1; i >= 0; i--)
                for (int j = ys.Length - 1; j >= 0; j--)
                    lcs[i, j] = xs[i] == ys[j] ? lcs[i + 1, j + 1] + 1 : Math.Max(lcs[i + 1, j], lcs[i, j + 1]);
            int p = 0, q = 0;
            while (p < xs.Length || q < ys.Length)
            {
                if (p < xs.Length && q < ys.Length && xs[p] == ys[q]) { ops.Add((' ', xs[p])); p++; q++; }
                else if (q < ys.Length && (p == xs.Length || lcs[p, q + 1] >= lcs[p + 1, q])) { ops.Add(('+', ys[q])); q++; }
                else { ops.Add(('-', xs[p])); p++; }
            }
        }
        else
        {
            ops.AddRange(xs.Select(l => ('-', l)));
            ops.AddRange(ys.Select(l => ('+', l)));
        }
        var full = x[..pre].Select(l => (' ', l)).Concat(ops).Concat(x[^suf..].Select(l => (' ', l))).ToList();
        var sb = new StringBuilder($"--- {fromName}\n+++ {toName}\n");
        var changes = Enumerable.Range(0, full.Count).Where(i => full[i].Item1 != ' ').ToList();
        int c = 0;
        while (c < changes.Count)
        {
            int last = c;
            while (last + 1 < changes.Count && changes[last + 1] - changes[last] <= 7) last++;
            int start = Math.Max(0, changes[c] - 3), end = Math.Min(full.Count, changes[last] + 4);
            int oldStart = full.Take(start).Count(o => o.Item1 != '+') + 1, newStart = full.Take(start).Count(o => o.Item1 != '-') + 1;
            var hunk = full.Skip(start).Take(end - start).ToList();
            sb.Append($"@@ -{oldStart},{hunk.Count(o => o.Item1 != '+')} +{newStart},{hunk.Count(o => o.Item1 != '-')} @@\n");
            foreach (var (op, line) in hunk) sb.Append(op).Append(line).Append('\n');
            c = last + 1;
        }
        return sb.ToString();
    }
}
