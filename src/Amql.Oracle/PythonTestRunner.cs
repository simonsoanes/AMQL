using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;

namespace Amql.Oracle;

/// <summary>
/// Runs a candidate program against a case's tests, in its own interpreter process with a
/// time limit (the candidate is the model's code, not a template): the program is executed,
/// the named function is called with each test's arguments, and the result is compared with
/// the expected value after normalising tuples to lists. Reports how many passed, which failed,
/// and the exception if the program or a call raised — the exception's name is the finding.
/// </summary>
public static class PythonTestRunner
{
    private const string Runner = """
        import sys, json
        req = json.loads(sys.stdin.read())
        ns = {"__name__": "__main__"}
        report = {"passed": 0, "total": len(req["tests"]), "wrong": [], "error": None, "found": False}
        def norm(x):
            if isinstance(x, (list, tuple)):
                return [norm(v) for v in x]
            if isinstance(x, dict):
                return {str(k): norm(v) for k, v in x.items()}
            if isinstance(x, bool) or not isinstance(x, float):
                return x
            return round(x, 6)
        try:
            exec(compile(req["code"], "<candidate>", "exec"), ns)
            fn = ns.get(req["function"])
            if not callable(fn):
                report["error"] = "missing function " + req["function"]
            else:
                report["found"] = True
                for i, t in enumerate(req["tests"]):
                    try:
                        got = norm(fn(*t["args"]))
                        if got == norm(t["expect"]):
                            report["passed"] += 1
                        else:
                            report["wrong"].append(i)
                    except BaseException as e:
                        report["error"] = report["error"] or type(e).__name__
                        report["wrong"].append(i)
        except BaseException as e:
            report["error"] = type(e).__name__
        sys.stdout.write(json.dumps(report))
        """;

    public sealed record Report(int Passed, int Total, IReadOnlyList<int> Wrong, string? Error)
    {
        public bool All => Passed == Total && Total > 0;
        public string Summary => Error is not null ? $"error: {Error}" : All ? "all passed" : $"{Passed}/{Total} passed";
    }

    public static string Executable = "python";

    public static Report Run(string code, string function, JsonArray tests, int timeoutMilliseconds = 5000)
    {
        var request = new JsonObject { ["code"] = code, ["function"] = function, ["tests"] = tests.DeepClone() }.ToJsonString();
        var info = new ProcessStartInfo(Executable, "-I -c \"" + Runner.Replace("\"", "\\\"") + "\"")
        {
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            UseShellExecute = false, CreateNoWindow = true, StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8,
        };
        using var process = Process.Start(info)!;
        process.StandardInput.Write(request);
        process.StandardInput.Close();
        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(timeoutMilliseconds))
        {
            try { process.Kill(entireProcessTree: true); } catch { }
            return new Report(0, tests.Count, Enumerable.Range(0, tests.Count).ToList(), "Timeout");
        }
        string output = stdout.Result.Trim();
        if (output.Length == 0)
        {
            return new Report(0, tests.Count, Enumerable.Range(0, tests.Count).ToList(), $"runner: {stderr.Result.Trim().Split('\n').LastOrDefault()}");
        }
        var o = JsonNode.Parse(output)!.AsObject();
        return new Report(o["passed"]!.GetValue<int>(), o["total"]!.GetValue<int>(), o["wrong"]!.AsArray().Select(x => x!.GetValue<int>()).ToList(),
            o["error"]?.GetValue<string>());
    }

    /// <summary>The first fenced python block in a reply, or the text after "Answer:" when there is none.</summary>
    public static string CodeFromReply(string reply)
    {
        int fence = reply.IndexOf("```python", StringComparison.OrdinalIgnoreCase);
        if (fence >= 0)
        {
            int start = reply.IndexOf('\n', fence);
            int end = reply.IndexOf("```", start >= 0 ? start : fence, StringComparison.Ordinal);
            if (start >= 0 && end > start)
            {
                return reply[(start + 1)..end].Trim();
            }
        }
        int any = reply.IndexOf("```", StringComparison.Ordinal);
        if (any >= 0)
        {
            int start = reply.IndexOf('\n', any);
            int end = reply.IndexOf("```", start >= 0 ? start : any, StringComparison.Ordinal);
            if (start >= 0 && end > start)
            {
                return reply[(start + 1)..end].Trim();
            }
        }
        int answer = reply.LastIndexOf("Answer:", StringComparison.OrdinalIgnoreCase);
        return reply[(answer >= 0 ? answer : 0)..].Trim();
    }
}
