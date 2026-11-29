using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Bench.Tools;

public sealed partial class CodingToolset
{
    private const int WindowLines = 600;
    private const int WindowChars = 60_000;

    private static readonly HashSet<string> NotExpanded = new(StringComparer.OrdinalIgnoreCase) { "bin", "obj", "node_modules", ".git", ".vs" };

    /// <summary>A fixed time for every file's 'modified', so results do not depend on the clock.</summary>
    private const string Modified = "2026-01-01T00:00:00Z";

    private ToolResult ReadFile(Args a)
    {
        string path = RequirePath(a, out string given);
        if (Files.DirectoryExists(path) && !Files.FileExists(path))
        {
            return Error($"That path is a directory, not a file: {given}. Use list_directory to see what is in it.");
        }
        if (!Files.TryRead(path, out string text))
        {
            return Error($"File not found: {given}");
        }
        var file = LineFile.Parse(text);
        int count = file.Lines.Count;
        int? startArg = a.Int("start_line"), endArg = a.Int("end_line");
        int first = Math.Clamp(startArg ?? 1, 1, count);
        int last = Math.Clamp(endArg ?? (startArg is null && count > WindowLines ? WindowLines : count), first, count);
        if (startArg is not null && endArg is null && last - first + 1 > WindowLines)
        {
            last = first + WindowLines - 1;
        }
        var lines = new List<string> { file.Header };
        int chars = 0, shownLast = first - 1;
        for (int i = first; i <= last; i++)
        {
            int cost = file.Lines[i - 1].Length + 14;
            if (chars + cost > WindowChars && i > first)
            {
                break;
            }
            chars += cost;
            lines.Add(file.Anchored(i));
            shownLast = i;
        }
        bool truncated = first > 1 || shownLast < count;
        var result = new JsonObject
        {
            ["success"] = true,
            ["path"] = Show(path),
            ["line_count"] = count,
            ["eol"] = file.Eol == "\r\n" ? "CRLF" : "LF",
            ["final_newline"] = file.FinalNewline,
            ["truncated"] = truncated,
        };
        if (truncated)
        {
            var outline = file.Outline(path);
            result["message"] = $"File has {count:N0} lines; showing lines {first}-{shownLast}. Use start_line/end_line to read further sections" +
                                (outline.Count > 0 ? " - the outline lists where each declaration starts." : ".");
            if (outline.Count > 0)
            {
                result["outline"] = string.Join('\n', outline);
            }
        }
        result["content"] = string.Join('\n', lines);
        return Ok(result);
    }

    private static readonly string[] ContentNames = ["content", "initial_content", "contents", "text", "body", "file_content"];

    private ToolResult CreateFile(Args a)
    {
        if (a.Has("edits") || a.Has("anchor") || a.Has("op"))
        {
            return Error("This looks like an edit_file call sent to create_file: it has edit operations, not file content. " +
                         "Call edit_file with these arguments, or send the whole file as 'content'.",
                new JsonObject { ["received_parameters"] = new JsonArray(a.All.Keys.Select(k => (JsonNode)JsonValue.Create(k)!).ToArray()) });
        }
        string path = RequirePath(a, out string given);
        string? content = a.Str(ContentNames);
        if (content is null)
        {
            return Error("Required parameter 'content' was not provided.");
        }
        content = Regex.Replace(content, @"\\u([0-9a-fA-F]{4})", m => ((char)Convert.ToInt32(m.Groups[1].Value, 16)).ToString());
        bool overwrite = a.Bool("overwrite", false, "replace", "force");
        if (Files.DirectoryExists(path) && !Files.FileExists(path))
        {
            return Error($"That path is a directory, not a file: {given}.");
        }
        bool existed = Files.TryRead(path, out string before);
        if (existed && !overwrite)
        {
            return Error($"File already exists: {given}",
                new JsonObject { ["hint"] = "Pass overwrite: true to replace it, or call edit_file to change part of it." });
        }
        // Parents that are files would make this a file inside a file.
        for (int i = path.IndexOf('/'); i >= 0; i = path.IndexOf('/', i + 1))
        {
            if (Files.FileExists(path[..i]))
            {
                return Error($"That path is a file, not a directory: {path[..i]}");
            }
        }
        Files.Write(path, content);
        Wrote();
        var file = LineFile.Parse(content);
        var result = new JsonObject
        {
            ["success"] = true,
            ["path"] = Show(path),
            ["lines"] = file.Lines.Count,
            ["message"] = $"{(existed ? "Replaced" : "Created")} {Show(path)} ({file.Lines.Count} lines)",
        };
        if (existed)
        {
            var old = LineFile.Parse(before).Lines.Where(l => l.Trim().Length > 0).ToList();
            var now = new HashSet<string>(file.Lines, StringComparer.Ordinal);
            var removed = old.Where(l => !now.Contains(l)).ToList();
            if (old.Count >= 8 && removed.Count >= 0.15 * old.Count)
            {
                result["overwrite_warning"] = $"This overwrite removed {removed.Count} of the {old.Count} non-blank lines the file had. Check that " +
                                              "nothing you meant to keep was lost; if it was, restore it with edit_file.";
                result["removed_lines_sample"] = new JsonArray(removed.Take(12).Select(l => (JsonNode)JsonValue.Create(l)!).ToArray());
            }
        }
        if (LineFile.Imbalance(path, content) is { } problem)
        {
            bool cut = problem.Contains("unclosed", StringComparison.Ordinal) || problem.Contains("unterminated", StringComparison.Ordinal);
            result["likely_truncated"] = cut;
            result["warning"] = cut
                ? $"The file was written, but the content looks cut off: {problem}."
                : $"The file was written, but it will not compile as it stands: {problem}.";
            result["hint"] = cut ? "Re-send the whole file with overwrite: true rather than patching it."
                : "Fix the bracket at the line named with edit_file.";
        }
        return Ok(result);
    }

    private ToolResult CreateDirectory(Args a)
    {
        string path = RequirePath(a, out string given);
        if (Files.FileExists(path))
        {
            return Error($"That path is a file, not a directory: {given}");
        }
        if (Files.DirectoryExists(path))
        {
            return Error($"Directory already exists: {given}");
        }
        Files.CreateDirectory(path);
        return Ok(new JsonObject { ["success"] = true, ["path"] = Show(path), ["message"] = $"Directory created successfully: {Show(path)}" });
    }

    private static string Size(int bytes) => bytes < 1024 ? $"{bytes} B" : bytes < 1 << 20 ? $"{bytes / 1024.0:F1} KB" : $"{bytes / 1048576.0:F1} MB";

    private int SizeOf(string relative) => Encoding.UTF8.GetByteCount(Files.Read(relative));

    private ToolResult ListDirectory(Args a)
    {
        string path = OptionalPath(a, out string given)!;
        if (Files.FileExists(path))
        {
            return Error($"That path is a file, not a directory: {given}. Use read_file to read it.");
        }
        if (!Files.DirectoryExists(path))
        {
            return Error($"Directory not found: {given}");
        }
        bool recursive = a.Bool("recursive");
        int depth = a.Int("max_depth") ?? (recursive ? 3 : 1);
        if (depth is < 1 or > 20)
        {
            return Error("max_depth must be between 1 and 20");
        }
        if (!recursive && a.Int("max_depth") is null)
        {
            depth = 1;
        }
        bool foldersOnly = a.Bool("folders_only"), counts = a.Bool("include_file_counts");
        var output = new StringBuilder();
        int directories = 0, files = 0;
        var skipped = new List<string>();

        void Walk(string dir, int level)
        {
            var children = Files.Children(dir).ToList();
            foreach (var (name, _) in children.Where(c => c.IsDirectory).OrderBy(c => c.Name, StringComparer.OrdinalIgnoreCase))
            {
                string child = dir.Length == 0 ? name : $"{dir}/{name}";
                directories++;
                bool expand = level < depth && !NotExpanded.Contains(name);
                output.Append(new string(' ', 2 * (level - 1))).Append(name).Append('/');
                if (counts) output.Append($" ({Files.FilesUnder(child).Count()} files)");
                if (level < depth && NotExpanded.Contains(name))
                {
                    output.Append(" (not expanded)");
                    skipped.Add(Show(child));
                }
                output.Append('\n');
                if (expand)
                {
                    Walk(child, level + 1);
                }
            }
            if (foldersOnly)
            {
                return;
            }
            foreach (var (name, _) in children.Where(c => !c.IsDirectory).OrderBy(c => c.Name, StringComparer.OrdinalIgnoreCase))
            {
                string child = dir.Length == 0 ? name : $"{dir}/{name}";
                files++;
                output.Append(new string(' ', 2 * (level - 1))).Append(name).Append("  ").Append(Size(SizeOf(child))).Append('\n');
            }
        }

        Walk(path, 1);
        var result = new JsonObject
        {
            ["success"] = true,
            ["path"] = Show(path),
            ["working_directory"] = Files.Display(Cwd),
            ["listing"] = output.Length == 0 ? "(empty)" : output.ToString().TrimEnd('\n'),
            ["recursive"] = recursive,
            ["max_depth"] = depth,
            ["folders_only"] = foldersOnly,
            ["include_file_counts"] = counts,
            ["directory_count"] = directories,
            ["file_count"] = files,
        };
        if (skipped.Count > 0)
        {
            result["skipped_directories"] = new JsonArray(skipped.Select(s => (JsonNode)JsonValue.Create(s)!).ToArray());
        }
        return Ok(result);
    }

    /// <summary>A glob as a regex over '/'-separated relative paths: ** spans segments, * and ? stay in one, {a,b} picks.</summary>
    internal static Regex GlobRegex(string pattern)
    {
        var sb = new StringBuilder("^");
        pattern = pattern.Replace('\\', '/').TrimStart('/');
        if (pattern.StartsWith("./", StringComparison.Ordinal)) pattern = pattern[2..];
        for (int i = 0; i < pattern.Length; i++)
        {
            char c = pattern[i];
            if (c == '*' && i + 1 < pattern.Length && pattern[i + 1] == '*')
            {
                bool slash = i + 2 < pattern.Length && pattern[i + 2] == '/';
                sb.Append(slash ? "(?:.*/)?" : ".*");
                i += slash ? 2 : 1;
            }
            else if (c == '*') sb.Append("[^/]*");
            else if (c == '?') sb.Append("[^/]");
            else if (c == '{')
            {
                int end = pattern.IndexOf('}', i);
                if (end < 0) { sb.Append(@"\{"); continue; }
                sb.Append("(?:").Append(string.Join('|', pattern[(i + 1)..end].Split(',').Select(Regex.Escape))).Append(')');
                i = end;
            }
            else sb.Append(Regex.Escape(c.ToString()));
        }
        return new Regex(sb.Append('$').ToString(), RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
    }

    private JsonObject FileEntry(string relative) => new()
    {
        ["path"] = Show(relative),
        ["name"] = relative[(relative.LastIndexOf('/') + 1)..],
        ["size"] = SizeOf(relative),
        ["modified"] = Modified,
    };

    private ToolResult Glob(Args a)
    {
        string pattern = a.Str("pattern") ?? throw new ArgumentException("Required parameter 'pattern' was not provided.");
        string? rootArg = a.Str("path");
        string root = rootArg is null ? Cwd : Files.Resolve(rootArg, Cwd) ?? throw new ArgumentException($"Access denied: {rootArg}");
        if (!Files.DirectoryExists(root))
        {
            return Error($"Directory not found: {rootArg}");
        }
        int max = Math.Clamp(a.Int("max_results") ?? 200, 1, 2000);
        var regex = GlobRegex(pattern);
        var matched = Files.FilesUnder(root).Where(f => regex.IsMatch(root.Length == 0 ? f : f[(root.Length + 1)..])).ToList();
        return Ok(new JsonObject
        {
            ["success"] = true,
            ["pattern"] = pattern,
            ["root"] = Show(root),
            ["files"] = new JsonArray(matched.Take(max).Select(f => (JsonNode)FileEntry(f)).ToArray()),
            ["count"] = Math.Min(max, matched.Count),
            ["total_matched"] = matched.Count,
            ["truncated"] = matched.Count > max,
        });
    }

    private ToolResult SearchFiles(Args a)
    {
        string pattern = a.Str("pattern") ?? throw new ArgumentException("Required parameter 'pattern' was not provided.");
        string root = OptionalPath(a, out string given)!;
        if (!Files.DirectoryExists(root))
        {
            return Error($"Directory not found: {given}");
        }
        int max = Math.Clamp(a.Int("max_results") ?? 100, 1, 1000);
        bool whole = pattern.Contains('/') || pattern.Contains('\\') || pattern.Contains("**", StringComparison.Ordinal);
        var regex = GlobRegex(pattern);
        var matched = Files.FilesUnder(root)
            .Where(f => whole ? regex.IsMatch(root.Length == 0 ? f : f[(root.Length + 1)..]) : regex.IsMatch(f[(f.LastIndexOf('/') + 1)..]))
            .ToList();
        return Ok(new JsonObject
        {
            ["success"] = true,
            ["pattern"] = pattern,
            ["search_path"] = Show(root),
            ["files"] = new JsonArray(matched.Take(max).Select(f => (JsonNode)FileEntry(f)).ToArray()),
            ["count"] = Math.Min(max, matched.Count),
            ["truncated"] = matched.Count > max,
        });
    }

    private ToolResult SearchFileContent(Args a)
    {
        string text = a.Str("search_text", "query", "pattern", "text") ?? throw new ArgumentException("Required parameter 'search_text' was not provided.");
        string root = OptionalPath(a, out string given)!;
        bool single = Files.FileExists(root);
        if (!single && !Files.DirectoryExists(root))
        {
            return Error($"Path not found (looked for both a directory and a file): {given}");
        }
        string filePattern = a.Str("file_pattern") ?? "*";
        bool useRegex = a.Bool("use_regex", true), caseSensitive = a.Bool("case_sensitive"), anchors = a.Bool("include_anchors", true);
        int maxFiles = Math.Clamp(a.Int("max_results") ?? 50, 1, 500);
        int perFile = a.Int("max_results") is { } m ? Math.Clamp(m, 1, 200) : 10;
        int requested = a.Int("context_lines") ?? 2;
        int context = Math.Clamp(requested, 0, 40);
        Regex regex;
        try
        {
            regex = new Regex(useRegex ? text : Regex.Escape(text),
                (caseSensitive ? RegexOptions.None : RegexOptions.IgnoreCase) | RegexOptions.CultureInvariant, TimeSpan.FromSeconds(2));
        }
        catch (ArgumentException e)
        {
            return Error($"Invalid regular expression: {e.Message}");
        }
        var nameRegex = GlobRegex(filePattern);
        var candidates = single ? [root] : Files.FilesUnder(root)
            .Where(f => !f.Split('/').SkipLast(1).Any(NotExpanded.Contains))
            .Where(f => nameRegex.IsMatch(f[(f.LastIndexOf('/') + 1)..])).ToList();
        var results = new JsonArray();
        int searched = 0, totalChars = 0;
        bool perFileCut = false, filesCut = false, sizeCut = false;
        foreach (string f in candidates)
        {
            searched++;
            var file = LineFile.Parse(Files.Read(f));
            var hits = new List<int>();
            try
            {
                for (int i = 0; i < file.Lines.Count; i++)
                {
                    if (regex.IsMatch(file.Lines[i])) hits.Add(i + 1);
                }
            }
            catch (RegexMatchTimeoutException)
            {
                return Error("The regular expression took too long to run; simplify it.");
            }
            if (hits.Count == 0) continue;
            if (results.Count == maxFiles)
            {
                filesCut = true;
                break;
            }
            var shown = hits.Take(perFile).ToList();
            perFileCut |= hits.Count > shown.Count;
            var keep = new SortedSet<int>();
            foreach (int h in shown)
            {
                for (int i = Math.Max(1, h - context); i <= Math.Min(file.Lines.Count, h + context); i++) keep.Add(i);
            }
            var block = new List<string>();
            int previous = 0;
            var hitSet = shown.ToHashSet();
            foreach (int i in keep)
            {
                if (previous != 0 && i != previous + 1) block.Add("⋯");
                string line = file.Lines[i - 1];
                if (line.Length > 500)
                {
                    var match = regex.Match(line);
                    int s = Math.Max(0, (match.Success ? match.Index : 0) - 200), e = Math.Min(line.Length, s + 400);
                    line = $"…{line[s..e]}… [line cut: characters {s + 1}-{e} of {line.Length}]";
                }
                block.Add($"{(hitSet.Contains(i) ? "> " : "  ")}{(anchors ? file.Anchor(i) : i.ToString())}{LineFile.Bar}{line}");
                previous = i;
            }
            string joined = string.Join('\n', block);
            totalChars += joined.Length;
            results.Add(new JsonObject
            {
                ["path"] = Show(f),
                ["match_count"] = hits.Count,
                ["returned_match_count"] = shown.Count,
                ["truncated"] = hits.Count > shown.Count,
                ["text"] = joined,
            });
            if (totalChars >= 200_000)
            {
                sizeCut = true;
                break;
            }
        }
        var result = new JsonObject
        {
            ["success"] = true,
            ["search_text"] = text,
            ["use_regex"] = useRegex,
            ["search_path"] = Show(root),
            ["searched_single_file"] = single,
            ["file_pattern"] = filePattern,
            ["case_sensitive"] = caseSensitive,
            ["include_anchors"] = anchors,
            ["files"] = results,
            ["files_matched"] = results.Count,
            ["files_searched"] = searched,
            ["timed_out"] = false,
            ["truncated"] = perFileCut || filesCut || sizeCut,
        };
        if (sizeCut)
            result["message"] = $"Stopped after {results.Count} matching files because the results reached 200000 characters; narrow the search.";
        else if (filesCut)
            result["message"] = $"Stopped after {results.Count} matching files; more files match. Raise 'max_results' or narrow the search.";
        else if (perFileCut)
            result["message"] = $"Some files had more matches than were returned (per-file limit {perFile}). Raise 'max_results' or narrow the search.";
        if (requested > 40)
            result["context_note"] = $"context_lines was {requested}; at most 40 are shown.";
        return Ok(result);
    }
}
