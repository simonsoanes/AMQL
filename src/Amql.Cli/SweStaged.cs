using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Bench;
using Amql.Bench.Sandbox;
using Amql.Bench.Tools;

namespace Amql.Cli;

/// <summary>
/// A staged attempt at a swe-bench task (<c>--staged</c>): the model first surveys the repository without changing it
/// and writes a work plan; each item of the plan is then worked in a conversation of its own, which starts from the
/// workspace the earlier items left and is told only the plan, the item, the state of the tests and the notes the
/// earlier items handed on. After each item the harness runs the workspace's own tests itself: an item whose work
/// does not build, or fails a test that passed before it, is thrown away and tried once more with the reason.
/// Several candidates may be run for an item (<c>--candidates</c>), the one that passes the most tests kept.
///
/// The judge is the tests the model can see (the repository's and those it writes): a task's hidden tests are never
/// run here, and nothing about them reaches the model.
/// </summary>
public static class SweStaged
{
    /// <summary>One item of a work plan.</summary>
    public sealed record Item(string Id, string Goal, string? Spec, string? Files, string? Check)
    {
        /// <summary>later, done or failed.</summary>
        public string State { get; set; } = "later";

        /// <summary>What the item's conversation handed on (its completion summary), or why it was thrown away.</summary>
        public string? Note { get; set; }
    }

    /// <summary>The workspace's own tests as the harness ran them.</summary>
    public sealed record Judgement(bool Built, string? BuildError, HashSet<string> Passed, List<(string Name, string Message)> Failed)
    {
        /// <summary>The state in words, for the model: whether it builds, how many tests pass, and the first failures.</summary>
        public string Describe(int maxFailures = 8)
        {
            if (!Built)
            {
                return $"The workspace does not build: {BuildError}";
            }
            var b = new StringBuilder($"The workspace builds; {Passed.Count} of its tests pass, {Failed.Count} fail");
            b.Append(Failed.Count == 0 ? "." : ":");
            foreach (var (name, message) in Failed.Take(maxFailures))
            {
                b.Append($"\n- {name}: {SweBench.Clip(message.Replace('\n', ' ').Trim(), 200)}");
            }
            if (Failed.Count > maxFailures)
            {
                b.Append($"\n- ({Failed.Count - maxFailures} more)");
            }
            return b.ToString();
        }

        /// <summary>Why work that led from <paramref name="before"/> to this is thrown away; null when it is kept.</summary>
        public string? Refusal(Judgement before)
        {
            if (!Built)
            {
                return $"it left the workspace not building: {BuildError}";
            }
            var broken = before.Passed.Where(t => !Passed.Contains(t)).Order(StringComparer.Ordinal).ToList();
            if (broken.Count == 0)
            {
                return null;
            }
            var why = Failed.ToDictionary(f => f.Name, f => f.Message, StringComparer.Ordinal);
            return $"{broken.Count} test(s) that passed before it no longer pass: " + string.Join("; ", broken.Take(5).Select(t =>
                why.TryGetValue(t, out string? m) ? $"{t} ({SweBench.Clip(m.Replace('\n', ' ').Trim(), 160)})" : $"{t} (removed)"));
        }
    }

    /// <summary>Builds a workspace and runs every test in it, in the sandbox.</summary>
    public static Judgement Judge(VirtualFileSystem files)
    {
        var run = CSharpSandbox.RunTests(files);
        if (!run.Build.Succeeded)
        {
            return new Judgement(false, string.Join("; ", run.Build.Errors.Take(3).Select(e => e.ToString())), [], []);
        }
        return new Judgement(true, null,
            run.Results.Where(r => r.Outcome == "passed").Select(r => r.Name).ToHashSet(StringComparer.Ordinal),
            [.. run.Results.Where(r => r.Outcome == "failed").Select(r => (r.Name, r.Message ?? ""))]);
    }

    /// <summary>The tools a survey may use: it reads, searches, builds and runs tests, and changes nothing.</summary>
    private static readonly HashSet<string> SurveyTools = new(StringComparer.Ordinal)
    {
        "read_file", "list_directory", "glob", "search_files", "search_file_content", "get_current_directory", "change_directory",
        "run_build", "list_test_suites", "run_tests", "get_test_results",
    };

    public static string SurveyPrompt(string problem, string state, int maxItems) => $$"""
        {{problem.Trim()}}

        # This step: survey and plan
        Do not change any file in this step. Read the documents and specification the issue points to in full, then the source
        files and the tests. Then answer with a work plan, as one JSON object and nothing else:
        {"items":[{"id":"<short-id>","goal":"<what must be true when the item is done>","spec":"<the file and section that has its rules>","files":"<the source files it touches>","check":"<how to test it>"}]}

        Rules for the plan:
        - 3 to {{maxItems}} items, in the order to do them. An item never depends on a later one.
        - Each item is small enough to implement and test on its own in about twenty steps.
        - Together the items cover every rule and requirement of the specification, not only what the existing tests exercise:
          the work is graded by tests you cannot see, written from the specification.

        # State of the workspace
        {{state}}
        """;

    public static string ItemPrompt(string problem, IReadOnlyList<Item> plan, int at, string state, string? refused)
    {
        var item = plan[at];
        var b = new StringBuilder();
        b.AppendLine(problem.Trim());
        b.AppendLine();
        b.AppendLine("# Work plan");
        b.AppendLine("This issue is worked through as a plan, one item at a time. Each item starts from the workspace the earlier ones left.");
        for (int i = 0; i < plan.Count; i++)
        {
            b.AppendLine($"- [{(i == at ? "now" : plan[i].State)}] {plan[i].Id}: {plan[i].Goal}");
        }
        b.AppendLine();
        b.AppendLine($"# Your item now: {item.Id}");
        b.AppendLine($"Goal: {item.Goal}");
        if (item.Spec is { Length: > 0 }) b.AppendLine($"Specification: {item.Spec}");
        if (item.Files is { Length: > 0 }) b.AppendLine($"Files: {item.Files}");
        if (item.Check is { Length: > 0 }) b.AppendLine($"Check: {item.Check}");
        b.AppendLine();
        b.AppendLine("# State of the workspace");
        b.AppendLine(state);
        var notes = plan.Take(at).Where(p => p.Note is { Length: > 0 }).ToList();
        if (notes.Count > 0)
        {
            b.AppendLine();
            b.AppendLine("# Notes from earlier items");
            foreach (var p in notes)
            {
                b.AppendLine($"- {p.Id} ({p.State}): {p.Note}");
            }
        }
        if (refused is not null)
        {
            b.AppendLine();
            b.AppendLine($"An earlier try at this item was thrown away because {refused}");
            b.AppendLine("The workspace is as it was before that try. Do it differently this time.");
        }
        b.AppendLine();
        b.AppendLine("""
            Work on this item only. First read its part of the specification in full. Write tests for it from the specification
            (add tests; never delete or weaken a test that exists), implement it, and run the tests until yours and every test that
            passed before pass. Your work is kept only if the workspace builds and no test that passed before fails. Then call
            report_completion, with a summary of what you did and what the later items need to know.
            """);
        return b.ToString();
    }

    /// <summary>A survey's answer read: the items of the first JSON object in it, at most <paramref name="maxItems"/>; empty when none can be read.</summary>
    public static List<Item> ParsePlan(string reply, int maxItems)
    {
        var items = new List<Item>();
        foreach (var o in SweImprove.JsonObjects(reply))
        {
            if (o["items"] is not JsonArray array)
            {
                continue;
            }
            var ids = new HashSet<string>(StringComparer.Ordinal);
            foreach (var node in array.OfType<JsonObject>())
            {
                string goal = Text(node["goal"]) ?? "";
                if (goal.Trim().Length == 0)
                {
                    continue;
                }
                string id = Text(node["id"]) is { Length: > 0 } given ? given.Trim() : $"item-{items.Count + 1}";
                while (!ids.Add(id))
                {
                    id += "-2";
                }
                items.Add(new Item(id, goal.Trim(), Text(node["spec"]), Text(node["files"]), Text(node["check"])));
                if (items.Count == maxItems)
                {
                    break;
                }
            }
            if (items.Count > 0)
            {
                break;
            }
        }
        return items;

        // A model may give a list where a string is asked for (the files of an item).
        static string? Text(JsonNode? n) => n switch
        {
            null => null,
            JsonValue v => v.ToString(),
            JsonArray a => string.Join(", ", a.Select(x => x?.ToString())),
            _ => n.ToJsonString(),
        };
    }

    /// <summary>Runs the staged attempt over <paramref name="workspace"/>, which ends holding the kept work. Returns the plan with each item's outcome.</summary>
    internal static List<Item> Run(HttpClient http, string endpoint, string model, SweTask task, JsonObject sampling, VirtualFileSystem workspace,
        string basePrompt, SweBench.AttemptOptions options, Action<string> log, SweBench.Tally tally, string? keepDir)
    {
        var before = Judge(workspace);

        // ── survey ──
        var survey = new CodingToolset(workspace.Clone(), task.Id);
        var readOnly = new JsonArray(survey.Definitions().Where(t => SurveyTools.Contains((string?)t?["function"]?["name"] ?? ""))
            .Select(t => t!.DeepClone()).ToArray());
        log("  survey");
        var (surveyed, answer) = SweBench.Converse(http, endpoint, model, survey, readOnly, basePrompt,
            SurveyPrompt(task.Problem, before.Describe(), options.MaxItems), sampling, Math.Min(task.MaxTurns, options.ItemTurns), log, tally, answerEnds: true);
        var plan = ParsePlan(answer, options.MaxItems);
        if (plan.Count == 0 && tally.Error is null)
        {
            // The survey ran out of turns, or answered with something else: ask once for the plan alone, with what it has read in view.
            log("  survey: no plan in the answer; asking for it");
            (surveyed, answer) = SweBench.Converse(http, endpoint, model, survey, [], basePrompt,
                "Stop exploring. Answer now with the work plan as one JSON object and nothing else, in the form given above.",
                sampling, 1, log, tally, answerEnds: true, messages: surveyed);
            plan = ParsePlan(answer, options.MaxItems);
        }
        Keep(keepDir, task.Id, "stage-00-survey.json", surveyed);
        options.Transcript?.Invoke(surveyed, readOnly);
        if (plan.Count == 0)
        {
            log("  survey: no plan; the issue is worked as one item");
            plan = [new Item("whole-issue", "Everything the issue asks for.", null, null, null)];
        }
        log($"  plan: {plan.Count} item(s): {string.Join(", ", plan.Select(p => p.Id))}");

        // ── items ──
        for (int at = 0; at < plan.Count && tally.Error is null; at++)
        {
            var item = plan[at];
            string? refused = null;
            (VirtualFileSystem Files, Judgement After, string? Note)? kept = null;
            // The candidates, then one more try told why they were thrown away.
            for (int round = 0; round < 2 && kept is null && tally.Error is null; round++)
            {
                int tries = round == 0 ? Math.Max(1, options.Candidates) : 1;
                string? lastRefusal = null;
                for (int c = 0; c < tries && tally.Error is null; c++)
                {
                    var files = workspace.Clone();
                    var toolset = new CodingToolset(files, task.Id);
                    var tools = toolset.Definitions();
                    var request = sampling;
                    if (c > 0)
                    {
                        // The same request again would give the same work: later candidates are sampled.
                        request = sampling.DeepClone().AsObject();
                        request["temperature"] = 0.8;
                    }
                    log($"  item {at + 1}/{plan.Count} {item.Id}{(tries > 1 ? $" candidate {c + 1}" : "")}{(round > 0 ? " (again)" : "")}");
                    var (messages, _) = SweBench.Converse(http, endpoint, model, toolset, tools, basePrompt,
                        ItemPrompt(task.Problem, plan, at, before.Describe(), refused), request, options.ItemTurns, log, tally);
                    Keep(keepDir, task.Id, $"stage-{at + 1:00}-{Safe(item.Id)}{(round > 0 ? "-again" : "")}{(c > 0 ? $"-c{c + 1}" : "")}.json", messages);
                    var after = Judge(files);
                    string? refusal = after.Refusal(before);
                    log($"    judged: {(refusal is null ? "kept" : "thrown away: " + SweBench.Clip(refusal, 200))}; {after.Passed.Count} pass, {after.Failed.Count} fail");
                    if (refusal is not null)
                    {
                        lastRefusal = refusal;
                        continue;
                    }
                    if (kept is null || after.Passed.Count > kept.Value.After.Passed.Count ||
                        (after.Passed.Count == kept.Value.After.Passed.Count && after.Failed.Count < kept.Value.After.Failed.Count))
                    {
                        string summary = $"{toolset.Completion?["summary"]} {toolset.Completion?["notes"]}".Trim();
                        kept = (files, after, summary.Length > 0 ? SweBench.Clip(summary.Replace('\n', ' '), 500) : null);
                        options.Transcript?.Invoke(messages, tools);
                    }
                }
                refused = lastRefusal;
            }
            if (kept is { } k)
            {
                workspace.ReplaceWith(k.Files);
                options.Checkpoint?.Invoke();
                before = k.After;
                item.State = "done";
                item.Note = k.Note;
            }
            else
            {
                item.State = "failed";
                item.Note = refused is null ? null : "thrown away: " + SweBench.Clip(refused, 300);
            }
        }
        if (keepDir is not null)
        {
            string dir = Path.Combine(keepDir, task.Id);
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "plan.json"), JsonSerializer.Serialize(plan, new JsonSerializerOptions { WriteIndented = true }));
        }
        return plan;
    }

    /// <summary>The plan with each item's outcome, for the improver.</summary>
    public static string Outcome(IReadOnlyList<Item> plan) => string.Join('\n', plan.Select(p =>
        $"- [{p.State}] {p.Id}: {SweBench.Clip(p.Goal, 160)}{(p.State == "failed" && p.Note is not null ? $" ({p.Note})" : "")}"));

    private static string Safe(string id) => new(id.Select(ch => char.IsLetterOrDigit(ch) || ch is '-' or '_' ? ch : '_').Take(40).ToArray());

    private static void Keep(string? keepDir, string task, string name, JsonArray messages)
    {
        if (keepDir is null)
        {
            return;
        }
        string dir = Path.Combine(keepDir, task);
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, name), messages.ToJsonString(new JsonSerializerOptions
        {
            WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        }));
    }
}
