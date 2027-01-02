using System.Text.Json.Nodes;
using Amql.Oracle;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// amql-cli oracle families | generate [--families a,b] [--per N --seed S] [--out cases.jsonl] [--rows rows.jsonl] [--python python]
    ///            | verify --cases cases.jsonl
    ///            | score --cases cases.jsonl --report bench-report.json
    /// </summary>
    private static int OracleCommand(string[] args)
    {
        string verb = Arg(args, 0) ?? throw new CliException("oracle requires families | generate | verify | score | bake");
        if (verb == "bake")
        {
            return OracleBake(args[1..]);
        }
        PythonRunner.Executable = OptionValue(args, "--python") ?? PythonRunner.Executable;
        switch (verb)
        {
            case "families":
                foreach (string f in OracleSet.Families)
                {
                    Console.WriteLine(f);
                }
                return ExitOk;
            case "generate":
            {
                var families = (OptionValue(args, "--families") ?? string.Join(",", OracleSet.Families)).Split(',', StringSplitOptions.RemoveEmptyEntries);
                foreach (string f in families)
                {
                    if (!OracleSet.Families.Contains(f))
                    {
                        throw new CliException($"unknown oracle family '{f}': {string.Join(", ", OracleSet.Families)}");
                    }
                }
                int per = IntOption(args, "--per", 10), seed = IntOption(args, "--seed", 1);
                string outPath = OptionValue(args, "--out") ?? throw new CliException("oracle generate requires --out <cases.jsonl>");
                // The methods cs.diagnose mutates are scanned from the repositories once and kept
                // beside the cases file, so a run does not re-compile hundreds of candidates.
                if (families.Contains("cs.diagnose"))
                {
                    string cache = OptionValue(args, "--methods-cache") ?? Path.Combine(Path.GetDirectoryName(Path.GetFullPath(outPath))!, "csharp-methods.jsonl");
                    if (File.Exists(cache))
                    {
                        OracleSet.CSharpMethods = File.ReadAllLines(cache).Where(l => l.Trim().Length > 0).Select(l => JsonNode.Parse(l)!["method"]!.GetValue<string>()).ToList();
                    }
                    var made = OracleSet.Generate(seed, families, per);
                    if (!File.Exists(cache))
                    {
                        File.WriteAllLines(cache, OracleSet.CSharpMethods!.Select(m => new JsonObject { ["method"] = m }.ToJsonString()));
                    }
                    Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
                    File.WriteAllLines(outPath, made.Select(c => c.ToJson().ToJsonString()));
                    Console.WriteLine($"wrote {made.Count} cases to {outPath}");
                    foreach (var g in made.GroupBy(c => c.Family))
                    {
                        Console.WriteLine($"  {g.Key,-12} {g.Count(),4} cases  e.g. {g.First().Id}: {g.First().Answer.Split('\n')[0]}");
                    }
                    if (OptionValue(args, "--rows") is { } rowsPath2)
                    {
                        File.WriteAllLines(rowsPath2, made.Select(c => new JsonObject { ["id"] = c.Id, ["category"] = c.Family, ["prompt"] = c.ToRow().Prompt, ["completion"] = c.ToRow().Completion, ["answer"] = c.Answer }.ToJsonString()));
                        Console.WriteLine($"wrote {made.Count} training rows to {rowsPath2}");
                    }
                    return ExitOk;
                }
                var cases = OracleSet.Generate(seed, families, per);
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outPath))!);
                File.WriteAllLines(outPath, cases.Select(c => c.ToJson().ToJsonString()));
                Console.WriteLine($"wrote {cases.Count} cases to {outPath}");
                foreach (var g in cases.GroupBy(c => c.Family))
                {
                    Console.WriteLine($"  {g.Key,-12} {g.Count(),4} cases  e.g. {g.First().Id}: {g.First().Answer.Split('\n')[0]}");
                }
                if (OptionValue(args, "--rows") is { } rowsPath)
                {
                    File.WriteAllLines(rowsPath, cases.Select(c => new JsonObject { ["id"] = c.Id, ["category"] = c.Family, ["prompt"] = c.ToRow().Prompt, ["completion"] = c.ToRow().Completion, ["answer"] = c.Answer }.ToJsonString()));
                    Console.WriteLine($"wrote {cases.Count} training rows to {rowsPath}");
                }
                return ExitOk;
            }
            case "score":
            {
                string casesPath = OptionValue(args, "--cases") ?? throw new CliException("oracle score requires --cases <cases.jsonl>");
                string reportPath = OptionValue(args, "--report") ?? throw new CliException("oracle score requires --report <bench report.json>");
                var cases = File.ReadAllLines(casesPath).Where(l => l.Trim().Length > 0).Select(OracleCase.FromJson).ToList();
                var report = JsonNode.Parse(File.ReadAllText(reportPath))!.AsObject();
                var results = OracleSet.Score(cases, report);
                if (results.Count == 0)
                {
                    throw new CliException("the report holds no writing cases (score: execute) to run");
                }
                Console.WriteLine($"{results.Count(r => r.All)} of {results.Count} programs passed every test");
                foreach (var g in results.GroupBy(r => r.Case.Function))
                {
                    var failures = g.Where(r => !r.All).ToList();
                    Console.WriteLine($"  {g.Key,-20} {g.Count() - failures.Count,3}/{g.Count()} passed" + (failures.Count == 0 ? "" : ": " + string.Join("; ", failures.Select(f => $"{f.Case.Id} {f.Summary}"))));
                }
                var kinds = results.Where(r => !r.All).GroupBy(r => r.Error ?? (r.Passed == 0 ? "no test passed" : "some results wrong"));
                foreach (var k in kinds)
                {
                    Console.WriteLine($"  failure '{k.Key}': {k.Count()}");
                }
                return ExitOk;
            }
            case "verify":
            {
                string casesPath = OptionValue(args, "--cases") ?? throw new CliException("oracle verify requires --cases <cases.jsonl>");
                var cases = File.ReadAllLines(casesPath).Where(l => l.Trim().Length > 0).Select(OracleCase.FromJson).ToList();
                int bad = 0;
                foreach (var (c, answer) in OracleSet.Verify(cases))
                {
                    if (c.Family.StartsWith("py.", StringComparison.Ordinal) && answer != c.Answer)
                    {
                        bad++;
                        Console.WriteLine($"{c.Id}: saved '{c.Answer}', the interpreter now gives '{answer}'");
                    }
                }
                Console.WriteLine(bad == 0 ? $"{cases.Count} cases, every Python answer confirmed by a fresh run" : $"{bad} of {cases.Count} cases disagree with a fresh run");
                return bad == 0 ? ExitOk : ExitNegativeResult;
            }
            default:
                throw new CliException("oracle requires families | generate | verify");
        }
    }
}
