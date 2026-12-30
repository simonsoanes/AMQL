using System.Text.Json.Nodes;
using Amql.Inference;
using Amql.Inference.Reasoning;

namespace Amql.Cli;

internal static partial class Program
{
    /// <summary>
    /// Rejection-sampling fine-tuning: the model answers the training problems several times,
    /// sampled; the replies that committed the right answer and finished become rows (the exact
    /// rendered prompt it saw and its own reply); a LoRA is trained on the rows; the held-out
    /// seeds are scored with and without the LoRA's patch. Every stage is an existing command run
    /// in this process, so each number comes from a saved report, and a stage whose output exists
    /// is skipped (pass --force to redo it).
    /// <para>
    /// The knobs are the experiment: <c>--rows</c> takes rows only from the named families, to see
    /// whether a gain in one can be had without the rows that may cost another; <c>--weight</c>
    /// sets how many problems each family contributes; <c>--layers</c>, <c>--rank</c>, <c>--lr</c>
    /// and <c>--steps</c> set how much of the model moves; <c>--scale</c> writes a copy of the
    /// patch with its deltas multiplied, to find how much of a trained change is worth keeping.</para>
    /// </summary>
    private static int EntailRft(string[] args)
    {
        var container = Arg(args, 0) ?? throw new CliException("entail rft requires a container directory");
        string weights = OptionValue(args, "--weights") ?? "stored";
        string suite = OptionValue(args, "--suite") ?? "expert";
        int trainSeed = IntOption(args, "--train-seed", 202);
        int level = IntOption(args, "--level", 1);
        string outDir = OptionValue(args, "--out") ?? "obj/intel/rft";
        string stage = OptionValue(args, "--stage") ?? "all";
        bool force = HasOption(args, "--force");
        var known = suite switch
        {
            "reasoning" => ProblemSuite.Families,
            "hard" => ProblemSuite.HardFamilies,
            "expert" => ProblemSuite.ExpertFamilies,
            _ => throw new CliException($"unknown suite '{suite}': use reasoning, hard or expert"),
        };

        // Which families train, and how many problems each: --weight "logic=8,routes=8" names the
        // families and their counts; without it, --per of every family of the suite.
        int per = IntOption(args, "--per", 8);
        bool weighted = OptionValue(args, "--weight") is not null;
        var counts = known.Keys.ToDictionary(f => f, f => weighted ? 0 : per, StringComparer.Ordinal);
        foreach (string part in (OptionValue(args, "--weight") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            var kv = part.Split('=');
            if (kv.Length != 2 || !counts.ContainsKey(kv[0]))
            {
                throw new CliException($"--weight '{part}': use family=count, with a family of the {suite} suite");
            }
            if (!int.TryParse(kv[1], out int n))
            {
                throw new CliException($"--weight '{part}': the count is not a whole number");
            }
            counts[kv[0]] = n;
        }
        if (counts.Values.All(n => n <= 0))
        {
            throw new CliException($"no problems to sample: --weight names no family of the {suite} suite with a count");
        }
        string[] rowsFamilies = (OptionValue(args, "--rows") ?? "all") == "all"
            ? [.. counts.Keys.Where(f => counts[f] > 0)]
            : OptionValue(args, "--rows")!.Split(',', StringSplitOptions.RemoveEmptyEntries);
        foreach (string f in rowsFamilies)
        {
            if (!counts.ContainsKey(f))
            {
                throw new CliException($"--rows '{f}' is not a family of the {suite} suite");
            }
        }
        int samples = IntOption(args, "--samples", 2);
        string temperature = OptionValue(args, "--temperature") ?? "0.8";
        int maxTokens = IntOption(args, "--max-tokens", 3072);
        // --effort is the template's reasoning effort; "off" is thinking off.
        string? effort = OptionValue(args, "--effort");
        bool think = HasOption(args, "--think") || (effort is not null && effort != "off");
        int perProblem = IntOption(args, "--per-problem", 1);
        // Every pass through the bench decodes several cases at once; base and LoRA runs take the
        // same lanes and the same effort, so the two are measured the same way.
        string[] benchCommon = ["--batch", Math.Clamp(IntOption(args, "--batch", GpuEngine.MaxBatch), 1, GpuEngine.MaxBatch).ToString(),
            .. (effort is null ? Array.Empty<string>() : ["--effort", effort]),
            .. (level == 1 ? Array.Empty<string>() : ["--level", level.ToString()])];

        string loraDir = Path.Combine(outDir, "lora");
        string casesPath = Path.Combine(outDir, "train-cases.jsonl");
        string trainPath = Path.Combine(outDir, "train.jsonl");
        string devPath = Path.Combine(outDir, "dev.jsonl");
        string patchPath = Path.Combine(loraDir, "patch.safetensors");
        Directory.CreateDirectory(Path.Combine(outDir, "samples"));
        string[] noThink = think ? [] : ["--no-think"];

        int Sample()
        {
            if (force || !File.Exists(casesPath))
            {
                var lines = new List<string>();
                foreach (string family in known.Keys)
                {
                    int i = 0;
                    foreach (var p in ProblemSuite.Generate(trainSeed, counts[family], [family], suite, level))
                    {
                        lines.Add(new JsonObject
                        {
                            ["id"] = $"{family}-{i++}", ["category"] = family,
                            ["prompt"] = p.Prompt + ProblemSuite.AnswerLine, ["answer"] = p.Answer.ToString(),
                        }.ToJsonString());
                    }
                }
                File.WriteAllLines(casesPath, lines);
            }
            for (int s = 1; s <= samples; s++)
            {
                string report = Path.Combine(outDir, "samples", $"s{s}.json");
                if (!force && File.Exists(report))
                {
                    Console.WriteLine($"sample {s}: {report} exists");
                    continue;
                }
                int code = EntailBench([container, "--weights", weights, "--cases", casesPath, "--max-tokens", maxTokens.ToString(),
                    "--temperature", temperature, "--top-p", "0.95", "--top-k", "20", "--sample-seed", s.ToString(),
                    .. noThink, .. benchCommon, "--report", report]);
                if (code != ExitOk)
                {
                    return code;
                }
            }
            return ExitOk;
        }

        int Filter()
        {
            var idOf = File.ReadAllLines(casesPath).Where(l => l.Length > 0).Select(l => JsonNode.Parse(l)!.AsObject())
                .ToDictionary(c => c["prompt"]!.GetValue<string>(), c => c["id"]!.GetValue<string>());
            var byId = new Dictionary<string, (string Category, string Answer, List<(string Reply, string Rendered)> Replies, int Tries, int Correct)>(StringComparer.Ordinal);
            foreach (string file in Directory.GetFiles(Path.Combine(outDir, "samples"), "s*.json").OrderBy(f => f, StringComparer.Ordinal))
            {
                foreach (var c in JsonNode.Parse(File.ReadAllText(file))!["cases"]!.AsArray().Select(c => c!.AsObject()))
                {
                    string id = idOf[c["prompt"]!.GetValue<string>()];
                    if (!byId.TryGetValue(id, out var row))
                    {
                        row = (c["category"]!.GetValue<string>(), c["answer"]!.GetValue<string>(), new List<(string Reply, string Rendered)>(), 0, 0);
                    }
                    row.Tries++;
                    if (c["outcome"]!.GetValue<string>() == "correct" && !(c["hit_budget"]?.GetValue<bool>() ?? false)
                        && c["rendered"] is not null && c["reply"] is not null)
                    {
                        row.Correct++;
                        string reply = c["reply"]!.GetValue<string>();
                        if (!row.Replies.Any(r => r.Reply == reply))
                        {
                            row.Replies.Add((reply, c["rendered"]!.GetValue<string>()));
                        }
                    }
                    byId[id] = row;
                }
            }
            var rows = byId.OrderBy(kv => kv.Key, StringComparer.Ordinal).ToList();
            var train = new List<JsonObject>();
            var dev = new List<JsonObject>();
            var seenFamily = new HashSet<string>(StringComparer.Ordinal);
            foreach (var (id, row) in rows)
            {
                if (!rowsFamilies.Contains(row.Category))
                {
                    continue;
                }
                // The shortest correct replies first: one that reaches the answer in fewer tokens is
                // the one that also fits the budget on a harder problem. The first problem of each
                // family goes to the dev set, the rest train.
                bool toDev = seenFamily.Add(row.Category);
                foreach (var (reply, rendered) in row.Replies.OrderBy(r => r.Reply.Length).Take(perProblem))
                {
                    (toDev ? dev : train).Add(new JsonObject
                    {
                        ["id"] = id, ["category"] = row.Category, ["prompt"] = rendered,
                        ["completion"] = reply + "<|im_end|>", ["answer"] = row.Answer,
                    });
                }
            }
            File.WriteAllLines(trainPath, train.Select(r => r.ToJsonString()));
            File.WriteAllLines(devPath, dev.Select(r => r.ToJsonString()));
            Console.WriteLine($"\nsampling: {rows.Count} problems x {samples} samples; {rows.Count(r => r.Value.Correct > 0)} solved at least once; " +
                $"{train.Count} training rows from {string.Join(", ", rowsFamilies)}, {dev.Count} dev rows");
            foreach (var g in rows.GroupBy(r => r.Value.Category))
            {
                Console.WriteLine($"  {g.Key,-12} {g.Count(),3} problems  {g.Count(r => r.Value.Correct > 0),3} solved  {g.Sum(r => r.Value.Correct),3}/{g.Sum(r => r.Value.Tries)} right");
            }
            return ExitOk;
        }

        int Train()
        {
            if (!force && File.Exists(patchPath))
            {
                Console.WriteLine($"train: {patchPath} exists");
                return ExitOk;
            }
            return LoraTrain([container, "--data", trainPath, "--eval", devPath, "--out", loraDir,
                "--layers", OptionValue(args, "--layers") ?? "36,37,38,39", "--rank", IntOption(args, "--rank", 16).ToString(),
                "--alpha", IntOption(args, "--alpha", 32).ToString(), "--lr", OptionValue(args, "--lr") ?? "0.001",
                "--steps", IntOption(args, "--steps", 80).ToString(), "--batch", IntOption(args, "--batch", 4).ToString(),
                "--weights", weights, "--device", "--seed", IntOption(args, "--seed", 7).ToString(), "--no-decode"]);
        }

        // A copy of the trained patch with every delta multiplied: a way to keep a fraction of what
        // a training moved, and to see where the gain ends and the damage begins.
        string ScaledPatch()
        {
            if (!double.TryParse(OptionValue(args, "--scale"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double scale) || scale is 1 or <= 0)
            {
                return patchPath;
            }
            var patch = WeightPatch.Load(patchPath);
            string scaled = Path.Combine(loraDir, $"patch-x{scale.ToString(System.Globalization.CultureInfo.InvariantCulture)}.safetensors");
            WeightPatch.Save(scaled, patch.Entries.Select(e => e with { Delta = e.Delta.Select(d => (float)(d * scale)).ToArray() }), patch.Model, patch.KeepStoredPrecision);
            Console.WriteLine($"wrote {scaled} (every delta x {scale})");
            return scaled;
        }

        int Evaluate(string patch)
        {
            int[] seeds = (OptionValue(args, "--eval-seeds") ?? "101,303").Split(',').Select(int.Parse).ToArray();
            int evalPer = IntOption(args, "--eval-per", 10);
            string[]? evalFamilies = OptionValue(args, "--eval-families")?.Split(',', StringSplitOptions.RemoveEmptyEntries);
            var summaries = new List<(string Seed, JsonObject Before, JsonObject After)>();
            foreach (int seed in seeds)
            {
                string cases = Path.Combine(outDir, $"eval-cases-{seed}.jsonl");
                File.WriteAllLines(cases, ProblemSuite.Generate(seed, evalPer, evalFamilies, suite, level).Select((p, i) => new JsonObject
                {
                    ["id"] = $"{p.Family}-{i}", ["category"] = p.Family, ["prompt"] = p.Prompt + ProblemSuite.AnswerLine, ["answer"] = p.Answer.ToString(),
                }.ToJsonString()));
                string before = Path.Combine(outDir, $"eval-{seed}-base.json");
                string after = Path.Combine(outDir, $"eval-{seed}-rft.json");
                string[] common = [container, "--weights", weights, "--cases", cases, "--max-tokens", maxTokens.ToString(), .. noThink, .. benchCommon];
                if ((force || !File.Exists(before)) && EntailBench([.. common, "--report", before]) != ExitOk)
                {
                    return ExitNegativeResult;
                }
                if ((force || !File.Exists(after)) && EntailBench([.. common, "--patch", patch, "--compare", before, "--report", after]) != ExitOk)
                {
                    return ExitNegativeResult;
                }
                summaries.Add((seed.ToString(), JsonNode.Parse(File.ReadAllText(before))!.AsObject(), JsonNode.Parse(File.ReadAllText(after))!.AsObject()));
            }
            var lines = new List<string> { "| seed | family | base | rft |", "|---|---|---:|---:|" };
            foreach (var (seed, b, a) in summaries)
            {
                foreach (var kv in a["summary"]!.AsObject())
                {
                    int bc = b["summary"]![kv.Key]!["correct"]!.GetValue<int>(), ac = kv.Value!["correct"]!.GetValue<int>(), n = kv.Value!["count"]!.GetValue<int>();
                    lines.Add($"| {seed} | {kv.Key} | {bc}/{n} | {ac}/{n} |");
                }
            }
            lines.Add("");
            lines.Add($"Thinking {(think ? "on" : "off")}{(effort is null ? "" : $" (effort {effort})")}; sampling at {temperature} temperature, {samples} samples; rows from {string.Join(", ", rowsFamilies)}, " +
                $"{perProblem} a problem; LoRA at layers {OptionValue(args, "--layers") ?? "36,37,38,39"}, rank {IntOption(args, "--rank", 16)}, " +
                $"lr {OptionValue(args, "--lr") ?? "0.001"}, {IntOption(args, "--steps", 80)} steps; patch: {Path.GetFileName(patch)}; " +
                $"bench passes {benchCommon[1]} at a time");
            File.WriteAllLines(Path.Combine(outDir, "summary.md"), lines);
            Console.WriteLine("\n" + string.Join('\n', lines));
            return ExitOk;
        }

        int All()
        {
            foreach (var s in new Func<int>[] { Sample, Filter, Train })
            {
                if (s() != ExitOk)
                {
                    return ExitNegativeResult;
                }
            }
            return Evaluate(ScaledPatch());
        }

        return stage switch
        {
            "all" => All(),
            "sample" => Sample(),
            "filter" => Filter(),
            "train" => Train(),
            "evaluate" => Evaluate(ScaledPatch()),
            _ => throw new CliException($"unknown stage '{stage}': use sample | filter | train | evaluate | all"),
        };
    }
}
