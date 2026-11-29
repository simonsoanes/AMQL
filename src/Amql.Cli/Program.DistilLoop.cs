using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Amql.Hf;
using Amql.Inference;
using Amql.Merge;
using Amql.Vindex3;

namespace Amql.Cli;

// ── distil loop: self-training towards a target prompt ───────────────────────
//
// The target is a teacher prompt: messages put ahead of every question (a
// system message, an earlier exchange). The loop teaches the bare model to
// answer as it does with them, with no data but what the model writes itself:
//
//   1. questions: the model writes questions the prompt changes the answer to,
//      and everyday ones it must not change (or they come from files); a share
//      of each is held out;
//   2. the teacher's answers to the target questions, and the bare model's to
//      the everyday ones (keep cases);
//   3. each round fits the stages in order, each on top of the edit so far
//      (the teacher captured once, the student under the current edit);
//   4. the edit is scored on the held-out questions: an answer counts when it
//      matches --expect (or, without it, starts as the teacher's does) and does
//      not match --penalise; everyday answers must still start as the bare
//      model's did;
//   5. the best round is kept; the loop stops at --target, when a round does
//      not improve, or when a layer's change passes --max-change.

internal static partial class Program
{
    // distil loop <container> --teacher <messages.json> --work <dir> --out <patch.safetensors>
    //   [--questions <file> | --self-probes 40] [--keep-questions <file> | --self-keep 30]
    //   [--heldout <file>] [--keep-heldout <file>] [--holdout 0.25]
    //   [--stages 0-5,6-17,18-23] [--rounds 4] [--ridge 0.1] [--keep-weight 1]
    //   [--expect <regex>] [--penalise <regex>] [--drop-sentences <regex>] [--reject <regex>]
    //   [--target 0.9] [--keep-floor 0.75] [--max-change 0.6] [--effort none] [--think] [--max-tokens 300]
    private static int DistilLoop(string[] args)
    {
        string dir = Arg(args, 0) ?? throw new CliException("distil loop requires a container directory");
        string work = OptionValue(args, "--work") ?? throw new CliException("--work <dir> is required");
        string outPath = OptionValue(args, "--out") ?? throw new CliException("--out <patch.safetensors> is required");
        string teacherPath = OptionValue(args, "--teacher") ?? throw new CliException("--teacher <messages.json> is required");
        var teacher = TeacherMessages(args);
        var stages = (OptionValue(args, "--stages") ?? "all").Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        int rounds = IntOption(args, "--rounds", 4);
        double target = DoubleOption(args, "--target", 0.9), keepFloor = DoubleOption(args, "--keep-floor", 0.75);
        double maxChange = DoubleOption(args, "--max-change", 0.6), holdout = DoubleOption(args, "--holdout", 0.25);
        var expect = OptionValue(args, "--expect") is { } ex ? new Regex(ex, RegexOptions.IgnoreCase) : null;
        var penalise = OptionValue(args, "--penalise") is { } pe ? new Regex(pe, RegexOptions.IgnoreCase) : null;
        int maxTokens = IntOption(args, "--max-tokens", 300);
        Directory.CreateDirectory(work);

        // Options passed through to answers / capture / fit.
        string[] Pass(params string[] names) => names.SelectMany(n =>
            HasOption(args, n) && OptionValue(args, n) is { } v && !v.StartsWith("--", StringComparison.Ordinal) ? new[] { n, v }
            : HasOption(args, n) ? new[] { n } : []).ToArray();
        var thinkArgs = Pass("--effort", "--think", "--component");

        // 1. Questions.
        var (train, heldout) = Questions(dir, args, "--questions", "--self-probes", "--heldout", holdout, work, "target", teacher, thinkArgs);
        var (keepTrain, keepHeldout) = Questions(dir, args, "--keep-questions", "--self-keep", "--keep-heldout", holdout, work, "keep", teacher, thinkArgs);
        Console.WriteLine($"questions: {train.Count} target + {keepTrain.Count} keep to fit, {heldout.Count} + {keepHeldout.Count} held out");

        // 2. Cases: the teacher's answers and the bare model's.
        string cases = Path.Combine(work, "cases.jsonl");
        if (!File.Exists(cases))
        {
            string qTrain = Path.Combine(work, "train.txt"), qKeep = Path.Combine(work, "keep.txt");
            File.WriteAllLines(qTrain, train);
            File.WriteAllLines(qKeep, keepTrain);
            Run(DistilAnswers, [dir, "--questions", qTrain, "--teacher", teacherPath, "--out", cases + ".part",
                .. thinkArgs, .. Pass("--drop-sentences", "--reject", "--max-tokens")]);
            if (keepTrain.Count > 0)
            {
                Run(DistilAnswers, [dir, "--questions", qKeep, "--keep", "--out", cases + ".part", "--append",
                    .. thinkArgs, .. Pass("--max-tokens")]);
            }
            File.Move(cases + ".part", cases);
        }

        // What the edit is scored against: the teacher on the held-out target
        // questions, the bare model on the held-out everyday ones.
        var reference = Answers(dir, heldout, teacher, null, args, maxTokens);
        var keepReference = Answers(dir, keepHeldout, [], null, args, maxTokens);
        var baseline = Score(dir, null, heldout, keepHeldout, reference, keepReference, expect, penalise, args, maxTokens);
        Console.WriteLine($"round 0 (no edit): target {baseline.Target:P0}, keep {baseline.Keep:P0}");

        var history = new JsonArray { RoundJson(0, baseline, 0, null) };
        string? current = null, best = null;
        var bestScore = baseline;
        double bestChange = 0;
        var clock = Stopwatch.StartNew();
        for (int round = 1; round <= rounds; round++)
        {
            // 3. Each stage on top of the edit so far.
            string? edit = current;
            for (int s = 0; s < stages.Length; s++)
            {
                string cache = Path.Combine(work, $"stage{s}");
                if (!File.Exists(Path.Combine(cache, "teacher.done")))
                {
                    Run(DistilCapture, [dir, "--cases", cases, "--teacher", teacherPath, "--layers", stages[s], "--cache", cache, "--only", "teacher", .. thinkArgs]);
                    File.WriteAllText(Path.Combine(cache, "teacher.done"), "");
                }
                foreach (string f in Directory.GetFiles(cache, "c*.done")) File.Delete(f);
                Run(DistilCapture, [dir, "--cases", cases, "--teacher", teacherPath, "--layers", stages[s], "--cache", cache, "--only", "student",
                    .. (edit is null ? Array.Empty<string>() : ["--patch", edit]), .. thinkArgs]);
                string next = Path.Combine(work, $"round{round}.stage{s}.safetensors");
                Run(DistilFit, [dir, "--cache", cache, "--out", next, .. (edit is null ? Array.Empty<string>() : ["--base-patch", edit]),
                    .. Pass("--ridge", "--keep-weight", "--decisive", "--component", "--suppress", "--suppress-weight", "--suppress-at"),
                    .. (HasOption(args, "--suppress") ? new[] { "--cases", cases } : [])]);
                edit = next;
            }

            // 4. Score it.
            double change = LargestChange(dir, edit!, args);
            var score = Score(dir, edit, heldout, keepHeldout, reference, keepReference, expect, penalise, args, maxTokens);
            bool better = score.Keep >= keepFloor && change <= maxChange && score.Target > bestScore.Target;
            Console.WriteLine($"round {round}: target {score.Target:P0}, keep {score.Keep:P0}, largest change {change:P0} of a layer" +
                              $"{(better ? " — best so far" : "")} ({clock.Elapsed.TotalMinutes:F1} min)");
            history.Add(RoundJson(round, score, change, edit));
            File.WriteAllText(Path.Combine(work, "loop.json"), history.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));

            // 5. Keep the best; stop when there is nothing more to gain.
            if (better)
            {
                (best, bestScore, bestChange) = (edit, score, change);
            }
            if (change > maxChange)
            {
                Console.WriteLine($"stopping: a layer changed by {change:P0}, past --max-change {maxChange:P0}");
                break;
            }
            if (score.Keep < keepFloor)
            {
                Console.WriteLine($"stopping: everyday answers fell to {score.Keep:P0}, below --keep-floor {keepFloor:P0}");
                break;
            }
            if (bestScore.Target >= target)
            {
                Console.WriteLine($"stopping: target {bestScore.Target:P0} reached");
                break;
            }
            if (!better && round > 1)
            {
                Console.WriteLine("stopping: the round did not improve on the best");
                break;
            }
            current = edit;
        }

        if (best is null)
        {
            Console.WriteLine("no round improved on the unedited model; no patch written");
            return ExitFailure;
        }
        File.Copy(best, outPath, overwrite: true);
        Console.WriteLine($"best: target {bestScore.Target:P0}, keep {bestScore.Keep:P0}, largest change {bestChange:P0}; saved {outPath}");
        Console.WriteLine("samples:");
        foreach (var (q, a) in bestScore.Samples.Take(6))
        {
            Console.WriteLine($"  Q: {q}\n     {OneLine(a, 300)}");
        }
        CliProgress.Result(new { command = "distil loop", target = bestScore.Target, keep = bestScore.Keep, change = bestChange, patch = outPath });
        return ExitOk;
    }

    private const int ExitFailure = 1;

    private static void Run(Func<string[], int> step, string[] args)
    {
        if (step(args) != ExitOk)
        {
            throw new CliException($"distil loop: a step failed ({string.Join(' ', args.Take(3))} ...)");
        }
    }

    private static JsonObject RoundJson(int round, LoopScore score, double change, string? patch) => new()
    {
        ["round"] = round,
        ["target"] = score.Target,
        ["keep"] = score.Keep,
        ["largest_change"] = change,
        ["patch"] = patch,
        ["answers"] = new JsonArray(score.Samples.Select(s => (JsonNode)new JsonObject { ["q"] = s.Q, ["a"] = s.A }).ToArray()),
    };

    private sealed record LoopScore(double Target, double Keep, List<(string Q, string A)> Samples);

    /// <summary>Questions from a file, or written by the model itself; split into fitted and held out.</summary>
    private static (List<string> Train, List<string> Heldout) Questions(string dir, string[] args, string fileOption, string selfOption,
        string heldoutOption, double holdout, string work, string kind, List<ChatMessage> teacher, string[] thinkArgs)
    {
        List<string> all;
        string saved = Path.Combine(work, $"{kind}.questions.txt");
        if (OptionValue(args, fileOption) is { } file)
        {
            all = Lines(file);
        }
        else if (File.Exists(saved))
        {
            all = Lines(saved);
        }
        else if (IntOption(args, selfOption, kind == "target" ? 40 : 30) is int n and > 0)
        {
            all = SelfQuestions(dir, args, kind, teacher, n);
            File.WriteAllLines(saved, all);
        }
        else
        {
            all = [];
        }
        if (OptionValue(args, heldoutOption) is { } heldoutFile)
        {
            return (all, Lines(heldoutFile));
        }
        int held = all.Count < 4 ? 0 : Math.Max(1, (int)Math.Round(all.Count * holdout));
        // Every k-th question is held out, so both halves cover the whole list.
        var heldout = new List<string>();
        var train = new List<string>();
        for (int i = 0; i < all.Count; i++)
        {
            (held > 0 && i % Math.Max(2, all.Count / held) == 1 && heldout.Count < held ? heldout : train).Add(all[i]);
        }
        return (train, heldout);
    }

    /// <summary>The model writes questions: ones the target prompt changes the answer to, or everyday ones it must not.</summary>
    private static List<string> SelfQuestions(string dir, string[] args, string kind, List<ChatMessage> teacher, int count)
    {
        string context = string.Join("\n\n", teacher.Select(m => $"[{m.Role}]\n{m.Content}"));
        string request = kind == "target"
            ? $"An assistant is given this context before every conversation:\n\n{context}\n\nWrite {count} different questions a user " +
              "might ask whose answers depend on that context. Vary the wording, length and angle; include indirect ones. " +
              "Write one question per line, with no numbering and nothing else."
            : $"Write {count} varied everyday questions a user might ask an assistant, on unrelated topics: science, history, " +
              "cooking, programming, maths, travel, writing. Write one question per line, with no numbering and nothing else.";
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args);
        using var _s = session;
        var ids = Greedy(engine, PromptIds(template, tokenizer, [], request, false,
            new Dictionary<string, JsonElement> { ["reasoning_effort"] = JsonSerializer.SerializeToElement("none") }), stop, 60 * count);
        string text = Regex.Replace(tokenizer.Decode(ids), @"<\|[^|]*\|>", "\n");
        var questions = text.Split('\n')
            .Select(l => Regex.Replace(l.Trim(), @"^(\d+[.)]|[-*•])\s*", "").Trim())
            .Where(l => l.Length is > 8 and < 300 && l.EndsWith('?'))
            .Distinct(StringComparer.OrdinalIgnoreCase).Take(count).ToList();
        Console.WriteLine($"the model wrote {questions.Count} {kind} questions");
        if (questions.Count < 4)
        {
            throw new CliException($"the model wrote only {questions.Count} usable {kind} questions; pass them in a file instead");
        }
        return questions;
    }

    /// <summary>Greedy answers to questions, with a prefix of messages and optionally an unbaked patch.</summary>
    private static List<int[]> Answers(string dir, List<string> questions, List<ChatMessage> prefix, string? patchPath, string[] args, int maxTokens)
    {
        if (questions.Count == 0) return [];
        var tokenizer = Tokenizer(dir);
        var template = ChatTemplate.Load(dir) ?? throw new CliException("the container has no chat template");
        var stop = ResolveStopTokens(dir, tokenizer);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var (session, engine, _) = DistilEngine(store, container, args, patchPath is null ? null : WeightPatch.Load(patchPath));
        using var _s = session;
        return questions.Select(q => Greedy(engine, PromptIds(template, tokenizer, prefix, q, HasOption(args, "--think"), EffortVariables(args)),
            stop, maxTokens)).ToList();
    }

    /// <summary>How far an answer starts as a reference does: the shared token prefix over the first 32 tokens.</summary>
    private static double Agreement(int[] answer, int[] reference)
    {
        int n = Math.Min(32, Math.Max(1, reference.Length)), same = 0;
        while (same < n && same < answer.Length && same < reference.Length && answer[same] == reference[same]) same++;
        return (double)same / n;
    }

    private static LoopScore Score(string dir, string? patch, List<string> heldout, List<string> keepHeldout, List<int[]> reference,
        List<int[]> keepReference, Regex? expect, Regex? penalise, string[] args, int maxTokens)
    {
        var tokenizer = Tokenizer(dir);
        var answers = Answers(dir, heldout, [], patch, args, maxTokens);
        var samples = new List<(string, string)>();
        double target = 0;
        for (int i = 0; i < answers.Count; i++)
        {
            string text = tokenizer.Decode(answers[i]);
            samples.Add((heldout[i], text));
            bool penalised = penalise?.IsMatch(text) == true;
            target += penalised ? 0 : expect is not null ? (expect.IsMatch(text) ? 1 : 0) : Agreement(answers[i], reference[i]);
        }
        var keep = Answers(dir, keepHeldout, [], patch, args, maxTokens);
        double kept = keep.Count == 0 ? 1 : keep.Select((a, i) => Agreement(a, keepReference[i])).Average();
        return new LoopScore(answers.Count == 0 ? 0 : target / answers.Count, kept, samples);
    }

    /// <summary>The largest |delta|/|W| over a patch's attention output projections.</summary>
    private static double LargestChange(string dir, string patchPath, string[] args)
    {
        var patch = WeightPatch.Load(patchPath);
        using var container = Vindex3Container.Open(dir);
        using var store = container.CreateOperandStore();
        var plan = Planner.Plan(container, OptionValue(args, "--component") ?? "target", store);
        var weights = new WeightLoader(store);
        double largest = 0;
        foreach (var layer in plan.Layers)
        {
            if (layer.Attention?.OProj is not { } o || !patch.TryGet(o.ObjectId, o.TensorName, out var entry)) continue;
            var shape = store.Resolve(o).Shape;
            var w = weights.Matrix(o, (int)shape[0], (int)shape[1]).Data;
            double dn = Math.Sqrt(entry!.Delta.Sum(x => (double)x * x)), wn = Math.Sqrt(w.Sum(x => (double)x * x));
            largest = Math.Max(largest, dn / wn);
        }
        return largest;
    }
}
