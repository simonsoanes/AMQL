using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Amql.Oracle;

/// <summary>
/// Makes cases: drafts a program from a seeded generator, runs it through the oracle that
/// owns its family (the Python interpreter, or Roslyn and this runtime for C#), and keeps the
/// answer the oracle gave. A draft whose own expectation disagrees with the oracle is a bug in
/// the generator and is refused rather than shipped. Writing cases are checked the other way
/// round: the reference program must pass every test, whose expected values a second, differently
/// written implementation produced. Cases are reproducible from their seed.
/// </summary>
public static class OracleSet
{
    public static readonly string[] Families = [.. PythonOracle.Families, .. PythonWriteOracle.Families, .. DotNetOracle.Families, .. CSharpWriteOracle.Families, .. CSharpDiagnoseOracle.Families];

    /// <summary>Methods from the repositories that compile alone, for cs.diagnose; found when null.</summary>
    public static IReadOnlyList<string>? CSharpMethods;

    private sealed record Drafted(int Index, string Family, string Prompt, string Program, string Solution, string? Expect);

    public static IReadOnlyList<OracleCase> Generate(int seed, IReadOnlyList<string> families, int perFamily)
    {
        var cases = new List<OracleCase>();
        foreach (string family in families)
        {
            bool python = family.StartsWith("py.", StringComparison.Ordinal);
            var r = new Random(seed * 7919 + Array.IndexOf(Families, family) * 104729 + 17);
            if (family == "cs.diagnose")
            {
                var methods = CSharpMethods ?? CSharpDiagnoseOracle.FindMethods(Math.Max(60, perFamily * 4)).ToList();
                CSharpMethods = methods;
                if (methods.Count == 0)
                {
                    throw new InvalidOperationException("cs.diagnose: no self-contained C# methods found under " + CSharpDiagnoseOracle.RepoRoot);
                }
                int made = 0;
                for (int attempt = 0; attempt < perFamily * 30 && made < perFamily; attempt++)
                {
                    var d = CSharpDiagnoseOracle.Draft(r, methods[r.Next(methods.Count)]);
                    if (d is null)
                    {
                        continue;
                    }
                    cases.Add(new OracleCase($"{family}-{made++}", family, d.Prompt, d.Diagnostic, d.Solution));
                }
                if (made < perFamily)
                {
                    throw new InvalidOperationException($"cs.diagnose: only {made} of {perFamily} cases from {methods.Count} methods; more methods or mutations are needed");
                }
                continue;
            }
            if (family == "py.write")
            {
                for (int i = 0; i < perFamily; i++)
                {
                    var d = PythonWriteOracle.Draft(r);
                    string function = Regex.Match(d.Prompt, @"Implement `(\w+)\(").Groups[1].Value;
                    // The reference must pass its own tests: the expected values came from a
                    // different implementation, so this is two constructions agreeing.
                    var report = PythonTestRunner.Run(d.Reference, function, d.Tests);
                    if (!report.All)
                    {
                        throw new InvalidOperationException($"py.write #{i} ({function}): the reference solution does not pass its tests: {report.Summary}\n{d.Reference}");
                    }
                    cases.Add(new OracleCase($"{family}-{i}", family, d.Prompt, $"tests: {report.Passed}/{report.Total}", d.Solution + (d.CheckNote is null ? "" : $" ({d.CheckNote})"),
                        d.Reference, d.Tests, function));
                }
                continue;
            }
            if (family == "cs.write")
            {
                for (int i = 0; i < perFamily; i++)
                {
                    var d = CSharpWriteOracle.Draft(r);
                    var report = CSharpCandidateRunner.Run(d.Reference, d.Method, d.Tests);
                    if (!report.All)
                    {
                        throw new InvalidOperationException($"cs.write #{i} ({d.Method}): the reference solution does not pass its tests: {report.Summary}\n{d.Reference}");
                    }
                    cases.Add(new OracleCase($"{family}-{i}", family, d.Prompt, $"tests: {report.Passed}/{report.Total}", d.Solution, d.Reference, d.Tests, d.Method));
                }
                continue;
            }
            var drafts = new List<Drafted>();
            for (int i = 0; i < perFamily; i++)
            {
                if (python)
                {
                    var d = PythonOracle.DraftCase(family, r);
                    drafts.Add(new(i, family, d.Prompt, d.Code, d.Solution, d.Expect));
                }
                else
                {
                    var d = DotNetOracle.DraftCase(family, r);
                    drafts.Add(new(i, family, d.Prompt, d.Source, d.Solution, d.Expect));
                }
            }
            // Python drafts run in one interpreter process; C# drafts compile and run here, one by one.
            var answers = python
                ? PythonRunner.Run(drafts.Select(d => (d.Index, d.Program))).ToDictionary(x => x.Id, x => x.Answer)
                : drafts.ToDictionary(d => d.Index, d => d.Program.Length == 0 ? d.Expect ?? "" : DotNetOracle.AnswerOf(d.Program));
            foreach (var draft in drafts)
            {
                // One line: an answer is given on one line, so a program's lines are joined with spaces.
                string answer = Fold(answers[draft.Index]).Replace(" \n", " ").Replace("\n", " ");
                if (string.IsNullOrWhiteSpace(answer))
                {
                    throw new InvalidOperationException($"{draft.Family} #{draft.Index}: the oracle produced an empty answer\n{draft.Program}");
                }
                if (draft.Expect is not null && Fold(draft.Expect) != answer)
                {
                    throw new InvalidOperationException($"{draft.Family} #{draft.Index}: the generator expects '{draft.Expect}' but the oracle says '{answer}'\n{draft.Program}\n{draft.Solution}");
                }
                cases.Add(new OracleCase($"{draft.Family}-{draft.Index}", draft.Family, draft.Prompt, answer, draft.Solution));
            }
        }
        return cases;
    }

    /// <summary>Re-checks saved cases against their oracle: the answer each program gives now.</summary>
    public static IReadOnlyList<(OracleCase Case, string Answer)> Verify(IEnumerable<OracleCase> cases)
    {
        var python = cases.Where(c => c.Family.StartsWith("py.", StringComparison.Ordinal) && !c.IsWriting).ToList();
        var run = PythonRunner.Run(python.Select((c, i) => (i, Code(c)))).ToDictionary(x => x.Id, x => x.Answer);
        var results = new List<(OracleCase, string)>();
        int k = 0;
        foreach (var c in cases)
        {
            results.Add((c, c.Family.StartsWith("py.", StringComparison.Ordinal) && !c.IsWriting ? run[k++] : c.Answer));
        }
        return results;
    }

    /// <summary>A writing case's result: how many of its tests the candidate passed, which it
    /// failed, and the failure's name — an exception, a compiler diagnostic, a timeout.</summary>
    public sealed record Scored(OracleCase Case, int Passed, int Total, IReadOnlyList<int> Wrong, string? Error)
    {
        public bool All => Passed == Total && Total > 0;
        public string Summary => Error is not null ? $"error: {Error}" : All ? "all passed" : $"{Passed}/{Total} passed";
    }

    /// <summary>Scores a bench report's writing cases by running the model's programs against
    /// their tests, in the language's own runner.</summary>
    public static IReadOnlyList<Scored> Score(IEnumerable<OracleCase> cases, JsonObject report)
    {
        var byId = cases.ToDictionary(c => c.Id);
        var results = new List<Scored>();
        foreach (var c in report["cases"]!.AsArray())
        {
            var o = c!.AsObject();
            string? id = o["case"]?.GetValue<string>() ?? o["id"]?.GetValue<string>();
            if (id is null || !byId.TryGetValue(id, out var oracleCase) || !oracleCase.IsWriting)
            {
                continue;
            }
            string reply = o["reply"]!.GetValue<string>();
            if (oracleCase.Family.StartsWith("cs.", StringComparison.Ordinal))
            {
                var r = CSharpCandidateRunner.Run(CSharpCandidateRunner.CodeFromReply(reply), oracleCase.Function!, oracleCase.Tests!);
                results.Add(new Scored(oracleCase, r.Passed, r.Total, r.Wrong, r.Error));
            }
            else
            {
                var r = PythonTestRunner.Run(PythonTestRunner.CodeFromReply(reply), oracleCase.Function!, oracleCase.Tests!);
                results.Add(new Scored(oracleCase, r.Passed, r.Total, r.Wrong, r.Error));
            }
        }
        return results;
    }

    private static string Code(OracleCase c)
    {
        int start = c.Prompt.IndexOf("```python\n", StringComparison.Ordinal);
        int end = c.Prompt.LastIndexOf("```", StringComparison.Ordinal);
        return start >= 0 ? c.Prompt[(start + "```python\n".Length)..end] : string.Empty;
    }

    private static string Fold(string s) => string.Join(' ', s.Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries));
}
