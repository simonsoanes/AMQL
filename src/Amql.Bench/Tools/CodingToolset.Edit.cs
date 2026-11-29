using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Bench.Tools;

public sealed partial class CodingToolset
{
    private sealed class EditOp
    {
        public required string Op;
        public int Index;
        public int Start;      // replace/delete: first line; insert: the anchor line (0 = TOP)
        public int End;        // replace/delete: last line
        public bool After;     // insert_after / EOF
        public List<string>? Content;
        public string? Find, Replace;
        public string Label = "";
    }

    private sealed class EditFailure(string message) : Exception(message);

    private static readonly Regex AnchorPattern = new(@"^\s*L(\d+)\s*[:│]\s*([0-9a-fA-F]+)", RegexOptions.Compiled);

    private ToolResult EditFile(Args a)
    {
        string path = RequirePath(a, out string given);
        if (!Files.TryRead(path, out string text))
        {
            return Files.DirectoryExists(path)
                ? Error($"That path is a directory, not a file: {given}. Use list_directory to see what is in it.")
                : Error($"File not found: {given}");
        }
        var file = LineFile.Parse(text);
        bool forceAll = a.Bool("force");
        JsonArray edits;
        try
        {
            edits = ParseEdits(a);
        }
        catch (EditFailure e)
        {
            return Error($"Could not parse 'edits': {e.Message}");
        }
        if (edits.Count == 0)
        {
            return Error("No edits supplied. Provide an 'edits' array of anchored operations.");
        }

        var ops = new List<EditOp>();
        var notes = new List<string>();
        bool force = forceAll;
        try
        {
            for (int i = 0; i < edits.Count; i++)
            {
                if (edits[i] is not JsonObject e)
                {
                    throw new EditFailure($"edit {i + 1} is not an object.");
                }
                ops.Add(ParseOp(e, i, file, notes));
                force |= e["force"] is JsonValue fv && fv.TryGetValue<bool>(out bool f) && f;
            }
            CheckOverlaps(ops);
        }
        catch (EditFailure e)
        {
            return Error(e.Message, new JsonObject { ["path"] = Show(path), ["edits_applied"] = 0 });
        }

        // Apply line edits bottom-up; tags follow the lines so fresh anchors can be found afterwards.
        var lines = file.Lines.Select(l => (Text: l, Tag: false)).ToList();
        var warnings = new List<string>();
        foreach (var op in ops.Where(o => o.Op != "replace_text").OrderByDescending(o => o.Op is "replace" or "delete" ? o.Start : o.After ? o.Start + 0.5 : o.Start - 0.5))
        {
            switch (op.Op)
            {
                case "replace":
                {
                    int removed = op.End - op.Start + 1;
                    lines.RemoveRange(op.Start - 1, removed);
                    lines.InsertRange(op.Start - 1, op.Content!.Select(c => (c, true)));
                    if (op.Content!.Count == 0)
                    {
                        Mark(lines, op.Start - 1);
                    }
                    if (removed > 1 && op.Content.Count > 0 && removed > op.Content.Count)
                    {
                        warnings.Add($"replace at L{op.Start}-L{op.End} removed {removed} line(s) and wrote {op.Content.Count} back, discarding " +
                                     $"{removed - op.Content.Count}. If you meant to change only L{op.End}, set the start anchor to that line (or omit 'end').");
                    }
                    break;
                }
                case "delete":
                    lines.RemoveRange(op.Start - 1, op.End - op.Start + 1);
                    Mark(lines, op.Start - 1);
                    break;
                default:
                {
                    int at = op.After ? op.Start : op.Start - 1;
                    at = Math.Clamp(at, 0, lines.Count);
                    lines.InsertRange(at, op.Content!.Select(c => (c, true)));
                    string anchorText = op.Start >= 1 && op.Start <= file.Lines.Count ? file.Lines[op.Start - 1] : "";
                    string adjacent = op.Content!.Count == 0 ? "" : op.After ? op.Content[0] : op.Content[^1];
                    if (anchorText.Trim().Length > 0 && adjacent == anchorText)
                    {
                        warnings.Add($"{op.Op} at L{op.Start} writes a copy of the anchor line next to it, so the line will appear twice. " +
                                     "If you meant to replace that line, use op 'replace'.");
                    }
                    break;
                }
            }
        }
        string updated = file.With(lines.Select(l => l.Text).ToList()).Text;
        bool textReplaced = false;
        foreach (var op in ops.Where(o => o.Op == "replace_text"))
        {
            if (!updated.Contains(op.Find!, StringComparison.Ordinal))
            {
                string note = Regex.IsMatch(op.Find!, @"\\[nrt]") ? " Note: 'find' is literal; \\n, \\r and \\t in it are not escapes. Use find_lines for several lines." : "";
                return Error($"replace_text: '{Clip(op.Find!, 200)}' not found in file.{note}",
                    new JsonObject { ["path"] = Show(path), ["edits_applied"] = 0 });
            }
            updated = updated.Replace(op.Find!, op.Replace!, StringComparison.Ordinal);
            textReplaced = true;
        }

        if (!force && LineFile.Imbalance(path, text) is null && LineFile.Imbalance(path, updated) is { } reason)
        {
            return Error($"Edit refused: it would leave {Show(path)} with {reason}, which it does not have now. Nothing was written and the " +
                         "file is unchanged. The edit content was probably cut off — re-send it complete (use 'content_lines' with one string " +
                         "per line). If the imbalance is deliberate (the next edit closes it), re-send this edit with \"force\": true.",
                new JsonObject
                {
                    ["blocked"] = true, ["likely_truncated"] = true, ["truncation_warning"] = reason,
                    ["path"] = Show(path), ["edits_applied"] = 0,
                });
        }

        Files.Write(path, updated);
        Wrote();
        var after = LineFile.Parse(updated);
        int delta = after.Lines.Count - file.Lines.Count;
        var result = new JsonObject
        {
            ["success"] = true,
            ["path"] = Show(path),
            ["likely_truncated"] = false,
            ["edits_applied"] = ops.Count,
            ["line_delta"] = delta,
            ["total_lines"] = after.Lines.Count,
            ["message"] = $"Applied {ops.Count} edit(s) to {Show(path)} ({(delta >= 0 ? "+" : "")}{delta} lines, {after.Lines.Count} total)",
        };
        if (warnings.Count > 0)
        {
            result["warnings"] = new JsonArray(warnings.Select(w => (JsonNode)JsonValue.Create(w)!).ToArray());
            result["warnings_hint"] = "The edits applied, but one or more of them probably did not do what you meant. Re-read the file and confirm before continuing.";
        }
        if (notes.Count > 0)
        {
            result["anchor_notes"] = new JsonArray(notes.Select(n => (JsonNode)JsonValue.Create(n)!).ToArray());
        }
        if (!textReplaced)
        {
            var ranges = new List<(int, int)>();
            for (int i = 0; i < lines.Count; i++)
            {
                if (!lines[i].Tag) continue;
                int start = i;
                while (i + 1 < lines.Count && lines[i + 1].Tag) i++;
                ranges.Add((start + 1, i + 1));
            }
            result["anchors_hint"] = "Current anchors around your edit(s) — use these for follow-up edits without re-reading:";
            result["anchors"] = after.Window(ranges, 3);
        }
        return Ok(result);
    }

    private static void Mark(List<(string Text, bool Tag)> lines, int removedAt)
    {
        int i = removedAt - 1 >= 0 ? removedAt - 1 : removedAt;
        if (i >= 0 && i < lines.Count)
        {
            lines[i] = (lines[i].Text, true);
        }
    }

    private static string Clip(string s, int max) => s.Length <= max ? s : s[..max] + "…";

    private static JsonArray ParseEdits(Args a)
    {
        var node = a.Node("edits");
        if (node is null)
        {
            if (a.Has("op"))
            {
                var single = new JsonObject();
                foreach (var (k, v) in a.All)
                {
                    if (k is "path" or "file_path" or "force") continue;
                    single[k] = v.TrimStart() is ['[' or '{', ..] ? Parse(v) : JsonValue.Create(v);
                }
                return [single];
            }
            throw new EditFailure("'edits' is required: an array of anchored operations.");
        }
        return node switch
        {
            JsonArray array => array,
            JsonObject one => [one.DeepClone()],
            _ => throw new EditFailure("'edits' must be an array of operations."),
        };

        static JsonNode? Parse(string v)
        {
            try { return JsonNode.Parse(v); } catch (System.Text.Json.JsonException) { return JsonValue.Create(v); }
        }
    }

    private static string? Text(JsonObject e, string name) => e[name] switch
    {
        null => null,
        JsonValue v when v.TryGetValue<string>(out string? s) => s,
        JsonValue v => v.ToJsonString(),
        _ => null,
    };

    private static List<string>? LinesOf(JsonObject e, string arrayName, string textName, string what, string label)
    {
        bool hasArray = e[arrayName] is not null, hasText = e[textName] is not null;
        if (hasArray && hasText)
        {
            throw new EditFailure($"{label} has both '{textName}' and '{arrayName}'; send one of them.");
        }
        if (hasArray)
        {
            if (e[arrayName] is not JsonArray array)
            {
                throw new EditFailure($"{label}: '{arrayName}' must be an array of strings, one per line.");
            }
            return array.Select(n => n is JsonValue v && v.TryGetValue<string>(out string? s) ? s : n?.ToJsonString() ?? "").ToList();
        }
        if (hasText)
        {
            return (Text(e, textName) ?? "").Replace("\r\n", "\n").Split('\n').ToList();
        }
        return null;
    }

    private static EditOp ParseOp(JsonObject e, int index, LineFile file, List<string> notes)
    {
        string op = Text(e, "op")?.Trim().ToLowerInvariant() ?? throw new EditFailure($"edit {index + 1} has no 'op'.");
        var result = new EditOp { Op = op, Index = index };
        switch (op)
        {
            case "replace":
            case "delete":
            {
                string? startText = Text(e, "anchor") ?? Text(e, "start");
                var (start, shiftStart) = ResolveAnchor(startText, "anchor", file, notes, insert: false, op);
                int end = start, shiftEnd = shiftStart;
                if (Text(e, "end") is { Length: > 0 } endText)
                {
                    (end, shiftEnd) = ResolveAnchor(endText, "end", file, notes, insert: false, op);
                    if (shiftEnd != shiftStart)
                    {
                        throw new EditFailure($"The {op} range's anchors are stale by different amounts (start moved {shiftStart:+0;-0;0}, end moved " +
                                              $"{shiftEnd:+0;-0;0}). Nothing was written. Check both anchors against these current lines and re-send:\n" +
                                              file.Window([(Math.Min(start, end), Math.Max(start, end))], 2));
                    }
                }
                if (end < start)
                {
                    throw new EditFailure($"Edit range end ({end}) is before start ({start}).");
                }
                result.Start = start;
                result.End = end;
                result.Label = $"{op} at L{start}{(end != start ? $"..L{end}" : "")}";
                var content = LinesOf(e, "content_lines", "content", "content", result.Label);
                if (op == "delete" && content is not null)
                {
                    throw new EditFailure($"{result.Label} carries content; a delete removes lines. Use op 'replace' to change them.");
                }
                if (op == "replace" && content is null)
                {
                    throw new EditFailure($"{result.Label} is missing 'content'. Provide the replacement text — preferably as 'content_lines', " +
                                          "one string per line — or use op 'delete' to remove the range.");
                }
                result.Content = content;
                return result;
            }
            case "insert_after":
            case "insert_before":
            {
                string? anchorText = Text(e, "anchor") ?? Text(e, "start") ?? Text(e, "end");
                var (line, _) = ResolveAnchor(anchorText, "anchor", file, notes, insert: true, op);
                result.After = op == "insert_after";
                if (line == int.MaxValue)
                {
                    line = file.Lines.Count;
                    result.After = true;
                }
                result.Start = line;
                result.Label = $"{op} at {(line == 0 ? "TOP" : $"L{line}")}";
                result.Content = LinesOf(e, "content_lines", "content", "content", result.Label)
                    ?? throw new EditFailure($"{result.Label} is missing 'content'. Provide the lines to insert — preferably as 'content_lines', one string per line.");
                return result;
            }
            case "replace_text":
            {
                var find = LinesOf(e, "find_lines", "find", "find", "replace_text");
                var replace = LinesOf(e, "replace_lines", "replace", "replace", "replace_text");
                string? findText = e["find_lines"] is not null ? string.Join(file.Eol, find!) : Text(e, "find");
                string? replaceText = e["replace_lines"] is not null ? string.Join(file.Eol, replace!) : Text(e, "replace");
                if (string.IsNullOrEmpty(findText))
                {
                    throw new EditFailure("replace_text requires a non-empty 'find' (or 'find_lines').");
                }
                if (replaceText is null)
                {
                    throw new EditFailure("replace_text is missing 'replace' (or 'replace_lines'); use \"\" to remove the text.");
                }
                result.Find = findText;
                result.Replace = replaceText;
                result.Label = "replace_text";
                return result;
            }
            default:
                throw new EditFailure($"unknown op '{op}'. Use replace, delete, insert_after, insert_before or replace_text.");
        }
    }

    /// <summary>The line an anchor names (0 for TOP, int.MaxValue for EOF) and how far it had moved.</summary>
    private static (int Line, int Shift) ResolveAnchor(string? anchor, string field, LineFile file, List<string> notes, bool insert, string op)
    {
        if (string.IsNullOrWhiteSpace(anchor))
        {
            throw new EditFailure($"'{field}' is required and was missing or empty. Expected an anchor of the form 'L<line>:<hash>' (or 'TOP'/'EOF').");
        }
        string trimmed = anchor.Trim();
        if (trimmed.Equals("TOP", StringComparison.OrdinalIgnoreCase) || trimmed.Equals("EOF", StringComparison.OrdinalIgnoreCase))
        {
            if (!insert)
            {
                throw new EditFailure($"'{field}' is {trimmed.ToUpperInvariant()}, which only an insert can use: to add lines at the start use " +
                                      "insert_before TOP, at the end insert_after EOF. A replace or delete needs the anchor of a real line.");
            }
            return (trimmed.Equals("TOP", StringComparison.OrdinalIgnoreCase) ? 0 : int.MaxValue, 0);
        }
        var m = AnchorPattern.Match(trimmed);
        if (!m.Success)
        {
            string why = !trimmed.StartsWith('L') && !trimmed.StartsWith('l') ? "" :
                !trimmed.Contains(':') && !trimmed.Contains(LineFile.Bar) ? " Missing ':' separating line number and hash." :
                !Regex.IsMatch(trimmed, @"^L\d+") ? " Line number must be a positive integer." : "";
            throw new EditFailure($"'{field}' is malformed: '{Clip(trimmed, 80)}'. Expected form 'L<line>:<hash>' (e.g. L42:a3f9c1), copied from read_file.{why}");
        }
        int n = int.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
        string hash = m.Groups[2].Value.ToLowerInvariant();
        if (hash.Length > 6) hash = hash[..6];
        if (n < 1)
        {
            throw new EditFailure($"'{field}' is malformed: '{trimmed}'. Line number must be a positive integer.");
        }
        if (n > file.Lines.Count)
        {
            throw new EditFailure($"'{field}' anchor {trimmed} points at line {n} but the file only has {file.Lines.Count} line(s). Re-read the file.");
        }
        if (LineFile.Hash(file.Lines[n - 1]) == hash)
        {
            return (n, 0);
        }
        if (hash is "a3f9c1" or "7c2b10")
        {
            throw new EditFailure($"'{field}' anchor {trimmed} uses {hash}, the placeholder hash from the tool's own description, not a hash from " +
                                  "this file. Copy the anchor of the line you mean from your read_file result.");
        }
        var same = Enumerable.Range(1, file.Lines.Count).Where(i => LineFile.Hash(file.Lines[i - 1]) == hash).ToList();
        if (same.Count == 1 && file.Lines[same[0] - 1].Trim().Length >= 4)
        {
            int moved = same[0] - n;
            notes.Add($"'{field}' anchor L{n}:{hash} was stale: that line is now L{same[0]}, the only line with that text, so the edit was applied " +
                      $"there. Anchors you took from the same read are probably off by {moved:+0;-0} too; use the fresh anchors returned with this result.");
            return (same[0], moved);
        }
        int near = same.Where(i => Math.Abs(i - n) <= 12).DefaultIfEmpty(0).First();
        if (near != 0)
        {
            throw new EditFailure($"'{field}' anchor mismatch at line {n}: {hash} is the hash of line {near} ({file.Anchored(near)}), not of line {n} " +
                                  $"({file.Anchored(n)}). The line number and the hash came from different lines - the file has not necessarily " +
                                  "changed. Resend with the anchor of the line you mean.");
        }
        throw new EditFailure($"'{field}' anchor mismatch at line {n}: expected hash {hash} but the line now hashes to {LineFile.Hash(file.Lines[n - 1])}. " +
                              "Either the file changed since you read it, or this hash was not copied from your latest read of it. Current line: " +
                              $"{file.Anchored(n)}. Re-read the file before retrying: resending this same anchor will fail again, and line {n} may no " +
                              "longer be the line you meant to edit.");
    }

    private static void CheckOverlaps(List<EditOp> ops)
    {
        var ranges = ops.Where(o => o.Op is "replace" or "delete").OrderBy(o => o.Start).ToList();
        for (int i = 1; i < ranges.Count; i++)
        {
            if (ranges[i].Start <= ranges[i - 1].End)
            {
                throw new EditFailure("Edit operations overlap the same line range; split them or widen a single replace.");
            }
        }
        var inserts = ops.Where(o => o.Op is "insert_after" or "insert_before")
            .Select(o => o.After ? o.Start + 0.5 : o.Start - 0.5).ToList();
        if (inserts.Count != inserts.Distinct().Count())
        {
            throw new EditFailure("Two insert operations target the same position; combine them into one.");
        }
        foreach (double at in inserts)
        {
            if (ranges.Any(r => at > r.Start && at < r.End))
            {
                throw new EditFailure("Edit operations overlap the same line range; an insert falls inside a range another edit replaces or deletes.");
            }
        }
    }
}
