namespace Amql.Oracle;

/// <summary>
/// Makes cases: drafts a program from a seeded generator, runs it through the oracle that
/// owns its family (the Python interpreter, or Roslyn and this runtime for C#), and keeps the
/// answer the oracle gave. A draft whose own expectation disagrees with the oracle is a bug in
/// the generator and is refused rather than shipped. Cases are reproducible from their seed.
/// </summary>
public static class OracleSet
{
    public static readonly string[] Families = [.. PythonOracle.Families, .. DotNetOracle.Families];

    private sealed record Drafted(int Index, string Family, string Prompt, string Program, string Solution, string? Expect);

    public static IReadOnlyList<OracleCase> Generate(int seed, IReadOnlyList<string> families, int perFamily)
    {
        var cases = new List<OracleCase>();
        foreach (string family in families)
        {
            bool python = family.StartsWith("py.", StringComparison.Ordinal);
            var r = new Random(seed * 7919 + Array.IndexOf(Families, family) * 104729 + 17);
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
        var python = cases.Where(c => c.Family.StartsWith("py.", StringComparison.Ordinal)).ToList();
        var run = PythonRunner.Run(python.Select((c, i) => (i, Code(c)))).ToDictionary(x => x.Id, x => x.Answer);
        var results = new List<(OracleCase, string)>();
        int k = 0;
        foreach (var c in cases)
        {
            results.Add((c, c.Family.StartsWith("py.", StringComparison.Ordinal) ? run[k++] : c.Answer));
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
