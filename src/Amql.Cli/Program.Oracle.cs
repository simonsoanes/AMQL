using System.Text.Json.Nodes;
using Amql.Oracle;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// amql-cli oracle families | generate [--families a,b] [--per N --seed S] [--out cases.jsonl] [--rows rows.jsonl] [--python python]
    ///            | verify --cases cases.jsonl
    /// </summary>
    private static int OracleCommand(string[] args)
    {
        string verb = Arg(args, 0) ?? throw new CliException("oracle requires families | generate | verify");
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
