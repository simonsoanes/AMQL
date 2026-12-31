using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Oracle;

/// <summary>
/// Runs a candidate C# program against a case's tests. The candidate (the class `Solution` the
/// model wrote) and a generated harness are built into a file-based app and run by `dotnet run`
/// in a process of their own, so a loop that never ends can be killed. The harness prints one
/// line per test: the formatted result, or the exception's type. Values are formatted by
/// <see cref="Format"/>: numbers in the invariant culture with six decimals at most, strings
/// quoted, arrays and dictionaries in JSON's shape with dictionary keys sorted, so the
/// expected values are formatted the same way on this side and compared as text.
/// </summary>
public static class CSharpCandidateRunner
{
    public sealed record Report(int Passed, int Total, IReadOnlyList<int> Wrong, string? Error, string? Detail = null)
    {
        public bool All => Passed == Total && Total > 0;
        public string Summary => Error is not null ? $"error: {Error}" : All ? "all passed" : $"{Passed}/{Total} passed" + (Detail is null ? "" : $" (saw: {Detail})");
    }

    public static string DotNet = "dotnet";
    public static string? WorkingDirectory;

    public static Report Run(string candidate, string method, JsonArray tests, int timeoutMilliseconds = 90000)
    {
        var source = new StringBuilder(CSharpWriteOracle.Usings);
        // The candidate is a class named Solution, or a bare method (the prompt allows either).
        string body = candidate.Trim();
        source.AppendLine(body.Contains("class Solution", StringComparison.Ordinal)
            ? body
            : "public static class Solution\n{\n" + string.Join("\n", body.Split('\n').Select(l => "    " + l)) + "\n}\n");
        source.AppendLine("public static class Program\n{\n    public static void Main()\n    {");
        for (int i = 0; i < tests.Count; i++)
        {
            var t = tests[i]!.AsObject();
            string args = string.Join(", ", t["args"]!.AsArray().Select(a => CSharpWriteOracle.Literal(a!)));
            source.AppendLine("        try { var r = Solution." + method + "(" + args + "); Console.WriteLine(\"R\\t\" + Format(r)); } catch (Exception e) { Console.WriteLine(\"E\\t\" + e.GetType().Name); }");
        }
        source.AppendLine("    }");
        // The result formatter, in the candidate's own process.
        source.AppendLine("""
    public static string Format(object? v)
    {
        switch (v)
        {
            case null: return "null";
            case string s: return "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
            case bool b: return b ? "true" : "false";
            case int i: return i.ToString(CultureInfo.InvariantCulture);
            case long l: return l.ToString(CultureInfo.InvariantCulture);
            case double d: return Math.Round(d, 6).ToString("R", CultureInfo.InvariantCulture);
            case System.Collections.IEnumerable seq:
            {
                var parts = new List<string>();
                foreach (object item in seq)
                {
                    if (item is System.Collections.Generic.KeyValuePair<string, int> kv) parts.Add("\"" + kv.Key + "\":" + kv.Value);
                    else parts.Add(Format(item));
                }
                return v is System.Collections.IDictionary ? "{" + string.Join(",", parts.OrderBy(p => p, StringComparer.Ordinal)) + "}" : "[" + string.Join(",", parts) + "]";
            }
            default: return v.ToString() ?? "null";
        }
    }
}
""");
        string dir = Path.Combine(WorkingDirectory ?? Path.GetTempPath(), "cs-candidate-" + Guid.NewGuid().ToString("N")[..8]);
        Directory.CreateDirectory(dir);
        string file = Path.Combine(dir, "Program.cs");
        try
        {
            File.WriteAllText(file, source.ToString(), new UTF8Encoding(false));
            var info = new ProcessStartInfo(DotNet, $"run \"{file}\" --verbosity quiet")
            {
                WorkingDirectory = dir,
                RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8,
            };
            using var process = Process.Start(info)!;
            var stdout = process.StandardOutput.ReadToEndAsync();
            var stderr = process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(timeoutMilliseconds))
            {
                try { process.Kill(entireProcessTree: true); } catch { }
                return new Report(0, tests.Count, Enumerable.Range(0, tests.Count).ToList(), "Timeout");
            }
            string out_ = stdout.Result, err = stderr.Result;
            var diagnostic = Regex.Match(out_ + "\n" + err, @"error (CS\d+)");
            if (diagnostic.Success)
            {
                return new Report(0, tests.Count, Enumerable.Range(0, tests.Count).ToList(), diagnostic.Groups[1].Value);
            }
            var lines = out_.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            int passed = 0;
            var wrong = new List<int>();
            string? error = null;
            for (int i = 0; i < tests.Count; i++)
            {
                string expect = FormatNode(tests[i]!["expect"]);
                string got = i < lines.Length ? lines[i] : "E\\tMissing";
                if (got.StartsWith("E\t"))
                {
                    error ??= got[2..];
                    wrong.Add(i);
                }
                else if (got.StartsWith("R\t") && got[2..] == expect)
                {
                    passed++;
                }
                else
                {
                    wrong.Add(i);
                }
            }
            return new Report(passed, tests.Count, wrong, error, lines.Length == 0 ? $"nothing printed; stderr: {err.Trim().Split('\n').FirstOrDefault()}" : string.Join(" | ", lines.Take(4)));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch { }
        }
    }

    /// <summary>An expected value as the harness would print it.</summary>
    public static string FormatNode(JsonNode? n) => n switch
    {
        JsonValue v when v.TryGetValue<int>(out int i) => i.ToString(CultureInfo.InvariantCulture),
        JsonValue v when v.TryGetValue<double>(out double d) => Math.Round(d, 6).ToString("R", CultureInfo.InvariantCulture),
        JsonValue v when v.TryGetValue<bool>(out bool b) => b ? "true" : "false",
        JsonValue v when v.TryGetValue<string>(out string s) => "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"",
        JsonArray a => "[" + string.Join(",", a.Select(FormatNode)) + "]",
        JsonObject o => "{" + string.Join(",", o.Select(kv => "\"" + kv.Key + "\":" + FormatNode(kv.Value)).OrderBy(x => x, StringComparer.Ordinal)) + "}",
        _ => "null",
    };

    /// <summary>The first fenced csharp block in a reply, or the text after "Answer:".</summary>
    public static string CodeFromReply(string reply)
    {
        foreach (string fence in new[] { "```csharp", "```cs", "```c#", "```" })
        {
            int at = reply.IndexOf(fence, StringComparison.OrdinalIgnoreCase);
            if (at < 0) continue;
            int start = reply.IndexOf('\n', at);
            int end = reply.IndexOf("```", start >= 0 ? start : at, StringComparison.Ordinal);
            if (start >= 0 && end > start)
            {
                return reply[(start + 1)..end].Trim();
            }
        }
        int answer = reply.LastIndexOf("Answer:", StringComparison.OrdinalIgnoreCase);
        return reply[(answer >= 0 ? answer : 0)..].Trim();
    }
}
