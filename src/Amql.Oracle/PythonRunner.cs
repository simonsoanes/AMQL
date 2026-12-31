using System.Diagnostics;
using System.Text;
using System.Text.Json.Nodes;

namespace Amql.Oracle;

/// <summary>
/// Runs generated Python one case at a time in the real interpreter, and reports what happened:
/// the text it printed, or the name of the exception it raised. One interpreter process serves a
/// whole batch (start-up is most of the cost), each case runs in a fresh namespace with its
/// output captured, and the process is started isolated (<c>-I</c>: no user site, no environment
/// variables, no current directory on the path). The generated programs come from templates and
/// touch nothing but arithmetic, strings and containers; the isolation is for the stray case.
/// </summary>
public static class PythonRunner
{
    private const string Runner = """
        import sys, json, io, contextlib
        for line in sys.stdin:
            if not line.strip():
                continue
            req = json.loads(line)
            ns = {"__name__": "__main__"}
            buf = io.StringIO()
            err = None
            with contextlib.redirect_stdout(buf):
                try:
                    exec(compile(req["code"], "<case>", "exec"), ns)
                except BaseException as e:
                    err = type(e).__name__
            sys.stdout.write(json.dumps({"id": req["id"], "out": buf.getvalue().strip(), "err": err}) + "\n")
            sys.stdout.flush()
        """;

    public sealed record Result(int Id, string Output, string? Error)
    {
        /// <summary>The answer a case's program gives: what it printed, and if it then raised, the
        /// exception's name after it (as a reader sees the run); the name alone when it printed nothing.</summary>
        public string Answer => Error is null ? Output : Output.Length == 0 ? Error : Output + " " + Error;
    }

    /// <summary>Where the interpreter is, when it is not <c>python</c> on the path.</summary>
    public static string Executable = "python";

    /// <summary>Runs each program and returns its result by id, in the order given.</summary>
    public static IReadOnlyList<Result> Run(IEnumerable<(int Id, string Code)> programs, int timeoutSeconds = 120)
    {
        var list = programs.ToList();
        if (list.Count == 0)
        {
            return [];
        }
        var info = new ProcessStartInfo(Executable, "-I -c \"" + Runner.Replace("\"", "\\\"") + "\"")
        {
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            UseShellExecute = false, StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8,
        };
        using var process = Process.Start(info)!;
        var stderr = process.StandardError.ReadToEndAsync();
        foreach (var (id, code) in list)
        {
            process.StandardInput.WriteLine(new JsonObject { ["id"] = id, ["code"] = code }.ToJsonString());
        }
        process.StandardInput.Close();
        var results = new Dictionary<int, Result>();
        string? line;
        while (results.Count < list.Count && (line = process.StandardOutput.ReadLine()) is not null)
        {
            var o = JsonNode.Parse(line)!.AsObject();
            results[o["id"]!.GetValue<int>()] = new(o["id"]!.GetValue<int>(), o["out"]!.GetValue<string>(), o["err"]?.GetValue<string>());
        }
        if (!process.WaitForExit(timeoutSeconds * 1000))
        {
            try { process.Kill(entireProcessTree: true); } catch { }
            throw new InvalidOperationException($"the Python runner did not finish {list.Count} cases in {timeoutSeconds}s");
        }
        var missing = list.Where(p => !results.ContainsKey(p.Id)).Select(p => p.Id).ToArray();
        if (missing.Length > 0)
        {
            throw new InvalidOperationException($"the Python runner returned nothing for cases {string.Join(", ", missing)}: {stderr.Result}");
        }
        return list.Select(p => results[p.Id]).ToList();
    }
}
