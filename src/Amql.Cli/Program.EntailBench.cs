using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Entail;
using Amql.Hf;
using Amql.Inference;
using Amql.Inference.Reasoning;
using Amql.Vindex3;

namespace Amql.Cli;

// ── entail bench: problem solving on generated, never-seen problems ──

internal static partial class Program
{
    /// <summary>
    /// <c>entail bench</c> measures problem solving: it generates novel problems
    /// (<see cref="ProblemSuite"/>) or reads a case file, lets the model reason with or without
    /// adapters, and scores only a committed answer. Each reply is classed as correct, wrong,
    /// looped, unfinished or without a number, and the report records how long it thought and
    /// whether the right number appeared in its thinking without being committed. With
    /// <c>--compare</c> it prints the change from an earlier report, case by case.
    /// </summary>
    private static int EntailBench(string[] args)
    {
        var containerDir = Arg(args, 0) ?? throw new CliException("entail bench requires a container directory");
        string tokenizerDir = ResolveTokenizerDir(containerDir, args);
        var tokenizer = Tokenizer(tokenizerDir);
        var stop = ResolveStopTokens(tokenizerDir, tokenizer);
        var template = ChatTemplate.Load(tokenizerDir);
        // --effort names a template's reasoning effort (Qwen4's: xhigh, high, low, off); "off"
        // is the model without reasoning, so the reply is read as a plain one.
        string? effort = OptionValue(args, "--effort");
        bool think = !args.Contains("--no-think") && effort != "off";
        var effortVariables = EffortVariables(args);
        // The token that closes reasoning in this model's own template: </think>, Gemma 4's <channel|>.
        // Where the close is several tokens (<|end_message|><|message_model|><|content_text|>),
        // its last: the answer starts after it, as {mark:think_close} reads it.
        string thinkClose = template?.Dialect.ThinkCloseMark is { Length: > 0 } mark
            ? tokenizer.EncodeToIds(mark) is { Count: > 1 } closeIds ? tokenizer.DecodeText(new List<int> { closeIds[^1] }, skipSpecialTokens: false) : mark
            : "</think>";
        int maxTokens = IntOption(args, "--max-tokens", think ? 2048 : 512);
        string? reportPath = OptionValue(args, "--report");
        // --score answer (the default) reads a committed number; --score tools reads what a
        // reply did with the tools in its prompt, and the code it produced.
        string score = OptionValue(args, "--score") ?? "answer";
        // --simulate N: answer up to N tool calls with simulated results (ToolSimulator) and let
        // the model go on, so a reply that looks around first can still reach its goal.
        int simulate = IntOption(args, "--simulate", 0);
        int imEnd = tokenizer.AddedTokenId("<|im_end|>") ?? -1;
        if (score is not ("answer" or "tools" or "text"))
        {
            throw new CliException($"unknown --score '{score}': use answer, text or tools");
        }
        // Text scoring asks for the answer line's text, compared as it stands (cases from `oracle`).
        // Greedy by default. Qwen's model cards ask for temperature 0.6, top-p 0.95 and
        // top-k 20 when thinking; each case draws from its own seed, so a run repeats.
        float temperature = float.Parse(OptionValue(args, "--temperature") ?? "0", System.Globalization.CultureInfo.InvariantCulture);
        var sampling = new SamplingConfig(
            Temperature: temperature,
            TopK: IntOption(args, "--top-k", 0),
            TopP: float.Parse(OptionValue(args, "--top-p") ?? "0", System.Globalization.CultureInfo.InvariantCulture));
        int sampleSeed = IntOption(args, "--sample-seed", 1);

        var cases = BenchCases(args);
        if (OptionValue(args, "--write-cases") is { } writePath)
        {
            File.WriteAllLines(writePath, cases.Select(c => new JsonObject
            {
                ["category"] = c.Family, ["prompt"] = c.Prompt, ["answer"] = c.Answer.ToString(),
            }.ToJsonString()));
            Console.WriteLine($"wrote {cases.Count} cases to {writePath}");
        }
        cases = cases.Take(IntOption(args, "--limit", cases.Count)).ToList();
        if (cases.Count == 0)
        {
            // --write-cases with --limit 0: the cases are the point, and there is nothing to run.
            if (OptionValue(args, "--write-cases") is not null)
            {
                Console.WriteLine("no case to run (--limit 0)");
                return ExitOk;
            }
            throw new CliException("no case to run");
        }

        int batch = Math.Clamp(IntOption(args, "--batch", 1), 1, GpuEngine.MaxBatch);
        if (batch > 1)
        {
            // Several cases decode at once, each in its own sequence, through the engine's batched
            // step. Only the plain path: adapters, --watch, tool scoring and simulation act per
            // token on one sequence, and the single-lane loop below keeps them.
            if (OptionValue(args, "--adapter") is not null || OptionValue(args, "--watch") is not null || score == "tools" || simulate > 0)
            {
                throw new CliException("--batch runs without --adapter, --watch, --score tools and --simulate");
            }
            return EntailBenchBatched(args, containerDir, tokenizer, stop, template, think, thinkClose, maxTokens, reportPath, cases, sampling, sampleSeed, batch, effortVariables,
                OptionValue(args, "--patch") is { } batchPatchPath ? WeightPatch.Load(batchPatchPath) : null, comparePath: OptionValue(args, "--compare"));
        }

        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        var adapters = OpenAdapters(args, tokenizerDir);
        // --patch: the model under an edit not yet baked in (what 'distil oracle' writes, for one).
        var benchPatch = OptionValue(args, "--patch") is { } patchPath ? WeightPatch.Load(patchPath) : null;
        var partner = new DecodeSession(Planner.Plan(container, OptionValue(args, "--component") ?? "target", store), store, benchPatch,
            EntailWorkingSet(args, container));
        var session = new SideBySideSession(partner, adapters)
        {
            PriorPrompt = ChatPriorFor(tokenizer),
        };

        // --watch TOKEN: the partner's probability of TOKEN at every step of the reply, before
        // any adapter acts, kept where it reaches 0.001. A threshold rule can be tuned from it.
        int? watched = null;
        if (OptionValue(args, "--watch") is { } watchText)
        {
            var ids = tokenizer.EncodeToIds(watchText);
            watched = ids.Count == 1 ? ids[0] : throw new CliException($"--watch '{watchText}' is {ids.Count} tokens, not one");
        }

        var details = new JsonArray();
        var rows = new List<(string Family, ReplyAnalysis A)>();
        var toolRows = new List<(string Family, ToolReplyAnalysis A)>();
        var clock = Stopwatch.StartNew();
        long allTokens = 0;
        for (int n = 0; n < cases.Count; n++)
        {
            var problem = cases[n];
            bool thinking = problem.Think ?? think;
            string rendered = problem.Raw ? problem.Prompt : EntailPrompt(problem.Prompt, template, chat: true, thinking, effortVariables);
            session.Reset();
            session.Prefill(tokenizer.EncodeToIds(rendered).ToArray());
            var reply = new List<int>();
            var pieces = new List<string>();
            int said = 0, steered = 0;
            bool hitBudget = true;
            var watch = watched is null ? null : new JsonArray();
            var rng = new Random(sampleSeed * 100003 + n);
            int turnStart = 0, simulated = 0;
            for (int i = 0; i < (problem.MaxTokens ?? maxTokens); i++)
            {
                if (watched is { } w && Softmax(session.Logits.Row(0), w) is var pw and >= 0.001)
                {
                    watch!.Add(new JsonArray(i, Math.Round(pw, 4)));
                }
                var (next, source) = temperature > 0 ? session.Sample(sampling, rng) : session.Choose();
                if (stop.Contains(next))
                {
                    // A turn that ends in a call gets its simulated result, and the model goes on.
                    if (simulated < simulate && next == imEnd
                        && ToolSimulator.LastCallIn(string.Concat(pieces.Skip(turnStart))) is { } lastCall)
                    {
                        simulated++;
                        string result = ToolSimulator.ResultTurn(ToolSimulator.Respond(lastCall.Tool, lastCall.Args), thinking);
                        var resultIds = tokenizer.EncodeToIds(result);
                        session.Step(next);
                        foreach (int id in resultIds.Skip(1))
                        {
                            session.Step(id);
                        }
                        reply.AddRange(resultIds);
                        pieces.Add(result);
                        for (int k = 1; k < resultIds.Count; k++)
                        {
                            pieces.Add(string.Empty);
                        }
                        turnStart = pieces.Count;
                        continue;
                    }
                    hitBudget = false;
                    break;
                }
                said += source == EntailTokenSource.Entail ? 1 : 0;
                steered += source == EntailTokenSource.Narrowed ? 1 : 0;
                reply.Add(next);
                pieces.Add(tokenizer.DecodeText(new List<int> { next }, skipSpecialTokens: false));
                session.Step(next);
            }
            allTokens += reply.Count;
            string expected = problem.Text ?? problem.Answer.ToString();
            string text = string.Concat(pieces);
            var a = problem.Execute is not null
                ? new ReplyAnalysis(ReplyOutcome.Unscored, null, true, 0, reply.Count, null, null, hitBudget)
                : ReplyAnalysis.Read(reply, pieces, expected, thinking, hitBudget, thinkClose, text: problem.Text is not null);
            JsonObject detail;
            if (score == "tools")
            {
                var t = ToolReplyAnalysis.Read(text, problem.Expect ?? "none");
                toolRows.Add((problem.Family, t));
                detail = new JsonObject
                {
                    ["id"] = problem.Id ?? n.ToString(), ["category"] = problem.Family, ["prompt"] = problem.Prompt,
                    ["expect"] = problem.Expect, ["outcome"] = t.Outcome.ToString().ToLowerInvariant(),
                    ["tool"] = t.FirstTool, ["tools"] = new JsonArray(t.Tools.Select(x => (JsonNode?)x).ToArray()),
                    ["simulated"] = simulated, ["opens_with_call"] = t.OpensWithCall, ["call_closed"] = t.CallClosed,
                    ["code_in_call"] = t.CodeInCall, ["written"] = t.Written, ["code_lines"] = t.CodeLines,
                    ["placeholders"] = new JsonArray(t.Placeholders.Select(p => (JsonNode?)p).ToArray()),
                    ["tokens"] = a.Tokens, ["loop_at"] = a.LoopAt, ["hit_budget"] = hitBudget, ["reply"] = text,
                };
                Console.Error.WriteLine($"[{n + 1}/{cases.Count}] {problem.Id ?? problem.Family,-15} {t.Outcome,-10} " +
                    $"{a.Tokens,5} tokens  tool {t.FirstTool ?? "-"}, {t.CodeLines} lines, {t.Placeholders.Count} placeholders");
            }
            else
            {
                rows.Add((problem.Family, a));
                detail = new JsonObject
                {
                    ["id"] = n, ["case"] = problem.Id, ["category"] = problem.Family, ["prompt"] = problem.Prompt, ["answer"] = expected,
                    ["outcome"] = a.Outcome.ToString().ToLowerInvariant(), ["given"] = a.Answer,
                    ["tokens"] = a.Tokens, ["thinking_tokens"] = a.ThinkingTokens,
                    ["loop_at"] = a.LoopAt, ["found_at"] = a.FoundAt,
                    ["hit_budget"] = hitBudget,
                    // The exact text that was prefilled and the exact text that came back, so a
                    // sampled reply can be trained on as it was seen (rejection sampling).
                    ["rendered"] = rendered, ["thinking"] = thinking, ["reply"] = text,
                };
                Console.Error.WriteLine($"[{n + 1}/{cases.Count}] {problem.Family,-15} {a.Outcome,-10} " +
                    $"{a.Tokens,5} tokens  expected {expected}, gave {a.Answer ?? "-"}");
            }
            if (watch is not null)
            {
                detail["watch"] = watch;
            }
            if (adapters.Count > 0)
            {
                detail["said"] = said;
                detail["steered"] = steered;
            }
            details.Add(detail);
        }

        var summary = score == "tools" ? PrintToolSummary(toolRows) : PrintBenchSummary(rows);
        double seconds = clock.Elapsed.TotalSeconds;
        Console.WriteLine($"{allTokens} tokens in {seconds:F0}s ({allTokens / Math.Max(seconds, 1e-9):F0} tokens/s)");
        if (partner.Runtime.Plan.DepthLoop is { } loop && (LoopDepth.RequestedIterations is not null || LoopDepth.RequestedExit is not null))
        {
            string exits = partner.Backend == "gpu" && partner.DeviceEngine() is { LoopExitSteps: > 0 } gpu
                ? $"; --loop-exit: {gpu.LoopExitSteps} steps ran {(double)gpu.LoopExitPasses / gpu.LoopExitSteps:F2} passes on average"
                : "";
            Console.WriteLine($"loop [{loop.Start}, {loop.End}) run {loop.Passes} times{exits}");
        }
        var report = new JsonObject
        {
            ["think"] = think, ["effort"] = effort, ["max_tokens"] = maxTokens, ["score"] = score,
            ["temperature"] = temperature, ["top_p"] = sampling.TopP, ["top_k"] = sampling.TopK, ["sample_seed"] = sampleSeed,
            ["adapters"] = OptionValue(args, "--adapter") ?? string.Empty,
            ["summary"] = summary, ["cases"] = details,
        };

        if (OptionValue(args, "--compare") is { } comparePath)
        {
            PrintBenchComparison(JsonNode.Parse(File.ReadAllText(comparePath))!.AsObject(), report);
        }
        if (reportPath is not null)
        {
            File.WriteAllText(reportPath, report.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
        adapters.ForEach(x => x.Dispose());
        return 0;
    }

    /// <summary>The problems to run: a case file's (<c>--cases</c>, lines of
    /// <c>{"category","prompt","answer"}</c>), or a generated suite.</summary>
    private static List<Problem> BenchCases(string[] args)
    {
        if (OptionValue(args, "--cases") is { } casesPath)
        {
            return File.ReadAllLines(casesPath).Where(l => l.Trim().Length > 0).Select(l =>
            {
                var o = JsonNode.Parse(l)!.AsObject();
                string answer = o["answer"]?.ToString() ?? "0";
                string score = OptionValue(args, "--score") ?? "answer";
                // A case whose reply is a program to run (`score: execute`) is not scored here.
                if (o["score"]?.GetValue<string>() == "execute")
                {
                    return new Problem(o["category"]?.GetValue<string>() ?? "cases", o["prompt"]!.GetValue<string>(), 0,
                        o["raw"]?.GetValue<bool>() ?? false, o["expect"]?.GetValue<string>(), o["max_tokens"]?.GetValue<int>(),
                        o["think"]?.GetValue<bool>(), o["id"]?.GetValue<string>(), null, o["function"]?.GetValue<string>() ?? "");
                }
                // With --score text (or a case that says so) the answer is text, compared as it stands:
                // "NameError", "[1, 2, 3]", "CS0103". Otherwise it is a whole number.
                if ((score == "text" || o["score"]?.GetValue<string>() == "text") && answer.Length > 0)
                {
                    return new Problem(o["category"]?.GetValue<string>() ?? "cases", o["prompt"]!.GetValue<string>(), 0,
                        o["raw"]?.GetValue<bool>() ?? false, o["expect"]?.GetValue<string>(), o["max_tokens"]?.GetValue<int>(),
                        o["think"]?.GetValue<bool>(), o["id"]?.GetValue<string>(), answer);
                }
                return new Problem(o["category"]?.GetValue<string>() ?? "cases", o["prompt"]!.GetValue<string>(),
                    long.TryParse(answer, out long v) ? v : throw new CliException($"answer '{answer}' is not a whole number (use --score text for text answers)"),
                    o["raw"]?.GetValue<bool>() ?? false, o["expect"]?.GetValue<string>(), o["max_tokens"]?.GetValue<int>(),
                    o["think"]?.GetValue<bool>(), o["id"]?.GetValue<string>());
            }).ToList();
        }
        string suite = OptionValue(args, "--suite") ?? "reasoning";
        var families = OptionValue(args, "--families")?.Split(',', StringSplitOptions.RemoveEmptyEntries);
        try
        {
            var problems = ProblemSuite.Generate(IntOption(args, "--seed", 7), IntOption(args, "--per", 10), families, suite, IntOption(args, "--level", 1));
            // The hard and expert suites always ask for an answer line. The first suite's prompts
            // stay as its published results had them unless it is asked for.
            return suite is "hard" or "expert" || args.Contains("--answer-line")
                ? problems.Select(p => p with { Prompt = p.Prompt + ProblemSuite.AnswerLine }).ToList()
                : problems;
        }
        catch (ArgumentException e)
        {
            throw new CliException(e.Message);
        }
    }

    private static readonly ReplyOutcome[] Outcomes = Enum.GetValues<ReplyOutcome>();

    private static JsonObject PrintToolSummary(List<(string Family, ToolReplyAnalysis A)> rows)
    {
        Console.WriteLine($"{"category",-10} {"right",9} {"written",8} {"talked",7} {"wrong",6} {"false",6} {"opens",6} {"code",6} {"with marks",11} {"marks",6}");
        var summary = new JsonObject();
        foreach (var group in rows.GroupBy(r => r.Family).Append(rows.GroupBy(_ => "overall").First()))
        {
            var g = group.Select(r => r.A).ToList();
            int Count(ToolOutcome o) => g.Count(a => a.Outcome == o);
            int right = Count(ToolOutcome.Called) + Count(ToolOutcome.Quiet);
            int withCode = g.Count(a => a.CodeLines > 0);
            int marked = g.Count(a => a.Placeholders.Count > 0);
            Console.WriteLine($"{group.Key,-10} {right,3}/{g.Count,-3} {100.0 * right / g.Count,3:F0}% {g.Count(a => a.Written),8} {Count(ToolOutcome.Talked),7} " +
                $"{Count(ToolOutcome.WrongTool),6} {Count(ToolOutcome.FalseCall),6} {g.Count(a => a.OpensWithCall),6} {withCode,6} " +
                $"{marked,11} {g.Sum(a => a.Placeholders.Count),6}");
            var s = new JsonObject
            {
                ["count"] = g.Count, ["right"] = right, ["written"] = g.Count(a => a.Written), ["opens_with_call"] = g.Count(a => a.OpensWithCall),
                ["with_code"] = withCode, ["with_placeholders"] = marked, ["placeholders"] = g.Sum(a => a.Placeholders.Count),
            };
            foreach (var o in Enum.GetValues<ToolOutcome>())
            {
                s[o.ToString().ToLowerInvariant()] = Count(o);
            }
            summary[group.Key] = s;
        }
        return summary;
    }

    private static JsonObject PrintBenchSummary(List<(string Family, ReplyAnalysis A)> rows)
    {
        Console.WriteLine($"{"family",-15} {"correct",9} {"wrong",6} {"none",5} {"looped",7} {"unfin",6} {"uncommitted",12} {"think",6}");
        var summary = new JsonObject();
        foreach (var group in rows.GroupBy(r => r.Family).Append(rows.GroupBy(_ => "overall").First()))
        {
            var g = group.Select(r => r.A).ToList();
            int Count(ReplyOutcome o) => g.Count(a => a.Outcome == o);
            // Right number written while thinking, but not committed as the answer.
            int uncommitted = g.Count(a => a.Outcome != ReplyOutcome.Correct && a.FoundWhileThinking);
            double meanThink = g.Average(a => (double)a.ThinkingTokens);
            int correct = Count(ReplyOutcome.Correct);
            Console.WriteLine($"{group.Key,-15} {correct,3}/{g.Count,-3} {100.0 * correct / g.Count,3:F0}% " +
                $"{Count(ReplyOutcome.Wrong),3} {Count(ReplyOutcome.NoNumber),5} {Count(ReplyOutcome.Looped),7} " +
                $"{Count(ReplyOutcome.Unfinished),6} {uncommitted,12} {meanThink,6:F0}");
            var s = new JsonObject { ["count"] = g.Count, ["uncommitted"] = uncommitted, ["mean_thinking"] = Math.Round(meanThink, 1) };
            foreach (var o in Outcomes)
            {
                s[o.ToString().ToLowerInvariant()] = Count(o);
            }
            summary[group.Key] = s;
        }
        return summary;
    }

    /// <summary>Prints, per family, the correct count before and after, and the cases that
    /// were won and lost, matched by prompt.</summary>
    private static void PrintBenchComparison(JsonObject before, JsonObject after)
    {
        var old = before["cases"]!.AsArray().Select(c => c!.AsObject())
            .GroupBy(c => c["prompt"]!.GetValue<string>()).ToDictionary(g => g.Key, g => g.First());
        int won = 0, lost = 0, matched = 0;
        var perFamily = new SortedDictionary<string, (int Before, int After, int Count)>(StringComparer.Ordinal);
        foreach (var c in after["cases"]!.AsArray().Select(c => c!.AsObject()))
        {
            if (!old.TryGetValue(c["prompt"]!.GetValue<string>(), out var o))
            {
                continue;
            }
            matched++;
            bool was = o["outcome"]!.GetValue<string>() == "correct", now = c["outcome"]!.GetValue<string>() == "correct";
            won += !was && now ? 1 : 0;
            lost += was && !now ? 1 : 0;
            string family = c["category"]!.GetValue<string>();
            var (b, a, n) = perFamily.GetValueOrDefault(family);
            perFamily[family] = (b + (was ? 1 : 0), a + (now ? 1 : 0), n + 1);
        }
        Console.WriteLine();
        Console.WriteLine($"compared with the earlier report on {matched} matching cases:");
        foreach (var (family, (b, a, n)) in perFamily)
        {
            Console.WriteLine($"  {family,-15} {b,3} -> {a,3} of {n} ({a - b:+0;-0;0})");
        }
        Console.WriteLine($"  won {won}, lost {lost}, net {won - lost:+0;-0;0}");
    }

    private sealed class BatchRun(Problem problem, string rendered, bool thinking, GpuSequence seq, float[] logits, Random rng)
    {
        public readonly Problem Problem = problem;
        public readonly string Rendered = rendered;
        public readonly bool Thinking = thinking;
        public readonly GpuSequence Seq = seq;
        public readonly Random Rng = rng;   // each case draws from its own seed, whatever shares its batch
        public float[] Logits = logits;
        public readonly List<int> Reply = new();
        public readonly List<string> Pieces = new();
        public bool HitBudget;
    }

    /// <summary>
    /// The bench with <paramref name="lanes"/> cases decoding at once, as <c>entail settle</c>
    /// runs: each case its own sequence, the engine stepping all of them per token, a finished
    /// reply leaving the batch and the next case taking its place. Greedy or sampled as the run
    /// says; each case draws from its own seed, so a run repeats. The scoring and the report are
    /// the single-lane loop's. The step is batched, so a near-tie token can fall differently from
    /// the single-lane path, where the GEMMs are shaped for one row; compare runs taken the same
    /// way.
    /// </summary>
    private static int EntailBenchBatched(string[] args, string containerDir, HfTokenizer tokenizer, IReadOnlySet<int> stop, ChatTemplate? template,
        bool think, string thinkClose, int maxTokens, string? reportPath, List<Problem> cases, SamplingConfig sampling, int sampleSeed,
        int lanes, IReadOnlyDictionary<string, JsonElement>? effortVariables, WeightPatch? patch, string? comparePath)
    {
        using var container = Vindex3Container.Open(containerDir);
        using var store = container.CreateOperandStore();
        using var session = new DecodeSession(Planner.Plan(container, OptionValue(args, "--component") ?? "target", store), store, patch, EntailWorkingSet(args, container));
        var engine = session.DeviceEngine() ?? throw new CliException($"entail bench --batch runs on the GPU engine ({session.GpuRefusal})");

        var clock = Stopwatch.StartNew();
        var waiting = new Queue<(int Index, Problem Problem)>(cases.Select((c, i) => (i, c)));
        var running = new List<(int Index, BatchRun Run)>();
        var outcomes = new (string Family, ReplyAnalysis A)?[cases.Count];
        var details = new JsonNode?[cases.Count];
        long allTokens = 0;
        int finished = 0;
        while (waiting.Count > 0 || running.Count > 0)
        {
            while (running.Count < lanes && waiting.TryDequeue(out var next))
            {
                bool thinking = next.Problem.Think ?? think;
                string rendered = next.Problem.Raw ? next.Problem.Prompt : EntailPrompt(next.Problem.Prompt, template, chat: true, thinking, effortVariables);
                var seq = engine.NewSequence();
                running.Add((next.Index, new BatchRun(next.Problem, rendered, thinking, seq,
                    engine.Prefill(seq, tokenizer.EncodeToIds(rendered).ToArray()), new Random(sampleSeed * 100003 + next.Index))));
            }

            // The next token of each; a reply that ends leaves the batch.
            for (int i = running.Count - 1; i >= 0; i--)
            {
                var run = running[i].Run;
                int token = sampling.Temperature > 0 ? Sampler.Sample(run.Logits, sampling, run.Rng) : Sampler.ArgMax(run.Logits);
                bool over = run.Reply.Count >= (run.Problem.MaxTokens ?? maxTokens);
                if (stop.Contains(token) || over)
                {
                    run.HitBudget = over && !stop.Contains(token);
                    int index = running[i].Index;
                    string expected = run.Problem.Text ?? run.Problem.Answer.ToString();
                    string text = string.Concat(run.Pieces);
                    var a = run.Problem.Execute is not null
                        ? new ReplyAnalysis(ReplyOutcome.Unscored, null, true, 0, run.Reply.Count, null, null, run.HitBudget)
                        : ReplyAnalysis.Read(run.Reply, run.Pieces, expected, run.Thinking, run.HitBudget, thinkClose, text: run.Problem.Text is not null);
                    outcomes[index] = (run.Problem.Family, a);
                    details[index] = new JsonObject
                    {
                        ["id"] = index, ["case"] = run.Problem.Id, ["category"] = run.Problem.Family, ["prompt"] = run.Problem.Prompt, ["answer"] = expected,
                        ["outcome"] = a.Outcome.ToString().ToLowerInvariant(), ["given"] = a.Answer,
                        ["tokens"] = a.Tokens, ["thinking_tokens"] = a.ThinkingTokens,
                        ["loop_at"] = a.LoopAt, ["found_at"] = a.FoundAt,
                        ["hit_budget"] = run.HitBudget,
                        ["rendered"] = run.Rendered, ["thinking"] = run.Thinking, ["reply"] = text,
                    };
                    allTokens += run.Reply.Count;
                    finished++;
                    Console.Error.WriteLine($"[{finished}/{cases.Count}] {run.Problem.Family,-15} {a.Outcome,-10} {a.Tokens,5} tokens  expected {expected}, gave {a.Answer ?? "-"}");
                    running.RemoveAt(i);
                    engine.Release(run.Seq);
                    continue;
                }
                run.Reply.Add(token);
                run.Pieces.Add(tokenizer.DecodeText(new[] { token }, skipSpecialTokens: false));
            }
            if (running.Count == 0)
            {
                continue;
            }
            var logits = engine.Step(running.Select(r => r.Run.Seq).ToList(), running.Select(r => r.Run.Reply[^1]).ToArray());
            for (int i = 0; i < running.Count; i++)
            {
                running[i].Run.Logits = logits[i];
            }
        }

        var rows = outcomes.Select(o => o!.Value).ToList();
        var summary = PrintBenchSummary(rows);
        double seconds = clock.Elapsed.TotalSeconds;
        Console.WriteLine($"{allTokens} tokens in {seconds:F0}s ({allTokens / Math.Max(seconds, 1e-9):F0} tokens/s, batch of {lanes})");
        var report = new JsonObject
        {
            ["think"] = think, ["effort"] = OptionValue(args, "--effort"), ["max_tokens"] = maxTokens, ["score"] = "answer", ["batch"] = lanes,
            ["temperature"] = sampling.Temperature, ["top_p"] = sampling.TopP, ["top_k"] = sampling.TopK, ["sample_seed"] = sampleSeed,
            ["adapters"] = string.Empty,
            ["summary"] = summary, ["cases"] = new JsonArray(details),
        };
        if (comparePath is not null)
        {
            PrintBenchComparison(JsonNode.Parse(File.ReadAllText(comparePath))!.AsObject(), report);
        }
        if (reportPath is not null)
        {
            File.WriteAllText(reportPath, report.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
        return ExitOk;
    }
}
