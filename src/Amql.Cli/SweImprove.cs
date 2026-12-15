using System.Globalization;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Bench;

namespace Amql.Cli;

/// <summary>
/// <c>amql-cli swe-bench improve</c>: recursive self-improvement over the coding benchmark (docs/swe-bench.md,
/// "Improving until every task passes"). Each round runs the tasks, grades them on their hidden tests and, while any
/// fails, asks an <b>improver</b> model to change what the next round runs with; then it runs again, until every task
/// passes or the rounds run out. By default the improver is the model under test itself, served by the same endpoint;
/// any OpenAI-compatible model can be named instead.
/// <para>
/// What an improvement can change, each chosen with <c>--improve</c>:
/// <list type="bullet">
/// <item><c>playbook</c> (always on): general lessons the improver writes, put in the system prompt.</item>
/// <item><c>entail</c>: an Entail program the improver writes, compiled by the server as an adapter run over the model
/// and, when it compiles, loaded beside the model (<c>PUT …/adapters/{name}</c>). A compile error is shown to the
/// improver in the next round.</item>
/// <item><c>lora</c>: a LoRA trained by the server (an adapter run) on the model's own replies in attempts the hidden
/// tests passed, and loaded into the model.</item>
/// </list>
/// Entail and LoRA need amql-server (adapter runs and live adapters). A round that resolves fewer tasks than the best
/// round so far is undone (playbook back, adapters it added removed) and the improver is told so.
/// </para>
/// </summary>
public static class SweImprove
{
    /// <summary>The longest playbook put in a system prompt.</summary>
    public const int MaxPlaybook = 6000;

    /// <summary>What the improver answered, as read from its reply.</summary>
    /// <param name="Error">Why the reply could not be read (no JSON object in it); null when it could.</param>
    public sealed record Improvement(string? Analysis, string? Playbook, string? EntailProgram, string? Error);

    /// <summary>A failed attempt as the improver is shown it.</summary>
    /// <param name="Evidence">What the agent could see of its own result: the state of the workspace's tests when it ended,
    /// and its work plan with each item's outcome when the attempt was staged.</param>
    public sealed record FailedAttempt(string Task, string Problem, string Grade, string? Error, string? Completion, string Steps, string LastReply,
        string? Evidence = null);

    private const string ImproverSystem = """
        You improve a coding agent: a language model that fixes issues in small C# repositories through tools (read_file, edit_file,
        create_file, run_build, run_tests, run_terminal, update_task_list, report_completion and others). Each task is graded by
        hidden tests the agent never sees. You are shown the agent's current playbook (guidance in its system prompt) and how it
        failed. Write a better playbook.

        Rules for the playbook:
        - General lessons that help on any task of this kind: how to explore, edit, build, test and verify; mistakes to avoid.
        - Every lesson answers something shown below: a step that went wrong, a test of its own the agent left failing, a part of
          the work it never reached. Say what to do in that situation, exactly. Advice the agent already follows changes nothing.
        - Never name a task, a file, a class or a fix from these tasks: the playbook must help on tasks it has not seen.
        - Short imperative lines, at most 40 lines. Keep the lessons that still apply, drop the ones that did not help.

        Answer with one JSON object and nothing else:
        {"analysis": "<why the attempts failed, briefly>", "playbook": "<the whole new playbook>"}
        """;

    private const string ImproverEntail = """

        You may also give the agent an Entail adapter: a program that runs beside the model, reads every token it reads and
        writes, and can say or forbid the next token (for instance to stop a loop, or to keep a tool call well formed). Only
        write one when a failure is a token-level habit a rule can fix exactly, and keep it small. It must compile: the
        language reference is below. Add it to the JSON as "entail": "<the whole program>"; leave the field out otherwise.
        An adapter from an earlier round stays loaded unless the round is undone.
        """;

    /// <summary>The improver's user message: the playbook, the score, each failure, and what happened last round.</summary>
    public static string ImproverPrompt(string playbook, int round, int resolved, int total, IReadOnlyList<FailedAttempt> failed,
        IReadOnlyList<string> notes)
    {
        var b = new StringBuilder();
        b.AppendLine($"Round {round}: {resolved} of {total} tasks resolved.");
        b.AppendLine();
        b.AppendLine("Current playbook:");
        b.AppendLine(playbook.Trim().Length > 0 ? playbook.Trim() : "(empty)");
        foreach (string note in notes)
        {
            b.AppendLine();
            b.AppendLine(note);
        }
        foreach (var f in failed)
        {
            b.AppendLine();
            b.AppendLine($"## Failed: {f.Task}");
            b.AppendLine($"Issue: {SweBench.Clip(f.Problem.Trim(), 1200)}");
            b.AppendLine($"Hidden tests: {f.Grade}");
            if (f.Error is { } e)
            {
                b.AppendLine($"Error: {SweBench.Clip(e, 600)}");
            }
            b.AppendLine($"Completion reported: {f.Completion ?? "none"}");
            if (f.Evidence is { Length: > 0 } evidence)
            {
                b.AppendLine("How it ended, as the agent could have seen for itself:");
                b.AppendLine(SweBench.Clip(evidence, 2400));
            }
            b.AppendLine("Steps (tool calls and the start of each result):");
            b.AppendLine(f.Steps);
            if (f.LastReply.Length > 0)
            {
                b.AppendLine($"Last reply: {SweBench.Clip(f.LastReply, 600)}");
            }
        }
        return b.ToString();
    }

    /// <summary>A failed attempt's steps from its transcript: each call with its arguments clipped and the start of its
    /// result, the last <paramref name="maxSteps"/> kept.</summary>
    public static (string Steps, string LastReply) Summarise(JsonArray messages, int maxSteps = 40)
    {
        var lines = new List<string>();
        var results = messages.OfType<JsonObject>().Where(m => (string?)m["role"] == "tool")
            .ToDictionary(m => (string?)m["tool_call_id"] ?? "", m => (string?)m["content"] ?? "");
        string last = "";
        foreach (var m in messages.OfType<JsonObject>().Where(m => (string?)m["role"] == "assistant"))
        {
            string content = ((string?)m["content"] ?? "").Trim();
            if (content.Length > 0)
            {
                last = content;
            }
            foreach (var call in (m["tool_calls"] as JsonArray ?? []).OfType<JsonObject>())
            {
                string name = (string?)call["function"]?["name"] ?? "?";
                string args = (string?)call["function"]?["arguments"] ?? "";
                string result = results.GetValueOrDefault((string?)call["id"] ?? "", "");
                lines.Add($"- {name}({SweBench.Clip(args.Replace('\n', ' '), 160)}) -> {SweBench.Clip(result.Replace('\n', ' '), 160)}");
            }
            if (m["tool_calls"] is null && content.Length > 0)
            {
                lines.Add($"- (no call) {SweBench.Clip(content.Replace('\n', ' '), 160)}");
            }
        }
        if (lines.Count > maxSteps)
        {
            lines = [$"- ({lines.Count - maxSteps} earlier steps left out)", .. lines.TakeLast(maxSteps)];
        }
        return (string.Join('\n', lines), last);
    }

    /// <summary>The improver's reply read: the first JSON object in it (a fenced block or bare), its playbook clipped to
    /// <see cref="MaxPlaybook"/>.</summary>
    public static Improvement Parse(string reply)
    {
        string text = reply;
        int think = text.LastIndexOf("</think>", StringComparison.Ordinal);
        if (think >= 0)
        {
            text = text[(think + 8)..];
        }
        foreach (int start in Enumerable.Range(0, text.Length).Where(i => text[i] == '{'))
        {
            if (Balanced(text, start) is not { } end)
            {
                continue;
            }
            try
            {
                if (JsonNode.Parse(text[start..(end + 1)]) is JsonObject o && (o["playbook"] is not null || o["entail"] is not null))
                {
                    string? playbook = (string?)o["playbook"];
                    if (playbook is { Length: > MaxPlaybook })
                    {
                        playbook = playbook[..MaxPlaybook];
                    }
                    string? entail = (string?)o["entail"];
                    return new Improvement((string?)o["analysis"], playbook, string.IsNullOrWhiteSpace(entail) ? null : entail, null);
                }
            }
            catch (JsonException)
            {
            }
            catch (InvalidOperationException)
            {
                // a field that is not a string
            }
        }
        return new Improvement(null, null, null, "the improver's reply holds no JSON object with a \"playbook\"");
    }

    /// <summary>Every JSON object a model's reply holds (fenced or bare, after any thinking), outermost first in reading order.</summary>
    internal static IEnumerable<JsonObject> JsonObjects(string reply)
    {
        string text = reply;
        int think = text.LastIndexOf("</think>", StringComparison.Ordinal);
        if (think >= 0)
        {
            text = text[(think + 8)..];
        }
        for (int start = 0; start < text.Length; start++)
        {
            if (text[start] != '{' || Balanced(text, start) is not { } end)
            {
                continue;
            }
            JsonObject? o = null;
            try
            {
                o = JsonNode.Parse(text[start..(end + 1)]) as JsonObject;
            }
            catch (JsonException)
            {
            }
            if (o is not null)
            {
                yield return o;
            }
        }
    }

    /// <summary>Where the JSON value opening at <paramref name="start"/> closes (strings and escapes respected).</summary>
    private static int? Balanced(string text, int start)
    {
        int depth = 0;
        bool inString = false;
        for (int i = start; i < text.Length; i++)
        {
            char c = text[i];
            if (inString)
            {
                if (c == '\\')
                {
                    i++;
                }
                else if (c == '"')
                {
                    inString = false;
                }
                continue;
            }
            if (c == '"')
            {
                inString = true;
            }
            else if (c == '{')
            {
                depth++;
            }
            else if (c == '}' && --depth == 0)
            {
                return i;
            }
        }
        return null;
    }

    /// <summary>
    /// Training lines from a passed attempt's transcript for a LoRA adapter run: one a reply that made calls, each the
    /// conversation up to and with that reply, with the tools offered (the server cuts the reply out as the completion,
    /// in the model's own call syntax). The system prompt is the one the attempt ran with.
    /// </summary>
    public static List<JsonObject> TrainingLines(string task, JsonArray messages, JsonArray tools, int max = 24)
    {
        var lines = new List<JsonObject>();
        for (int i = 0; i < messages.Count && lines.Count < max; i++)
        {
            if (messages[i] is JsonObject { } m && (string?)m["role"] == "assistant" && m["tool_calls"] is JsonArray { Count: > 0 })
            {
                lines.Add(new JsonObject
                {
                    ["id"] = $"{task}-{i}",
                    ["messages"] = new JsonArray(messages.Take(i + 1).Select(x => x?.DeepClone()).ToArray()),
                    ["tools"] = tools.DeepClone(),
                });
            }
        }
        return lines;
    }

    // ── the command ─────────────────────────────────────────────────────────

    // swe-bench improve --endpoint <url/v1> [--model m] [--api-key k] [--rounds 10] [--improve playbook,entail,lora]
    //   [--improver-endpoint <url/v1>] [--improver-model m] [--improver-key k] [--improver-max-tokens 8192]
    //   [--teacher-endpoint <url/v1> --teacher-model m [--teacher-key k] [--teacher-max-tokens 16384] [--teacher-effort e] [--teacher-request <json>]]
    //   [--playbook <file>] [--failing-only] [--continue] [--entail-reference <file>] [--lora-arguments "--rank 8 …"]
    //   [--staged [--item-turns 30] [--max-items 12] [--candidates 1]]
    //   and every swe-bench run option (--tasks, --task, --effort/--no-think, --max-tokens, --temperature, --out, --quiet, …)
    public static int Run(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        string endpoint = (option(args, "--endpoint") ?? "http://127.0.0.1:8080/v1").TrimEnd('/');
        string model = option(args, "--model") ?? "default";
        string? key = option(args, "--api-key") ?? Environment.GetEnvironmentVariable("AMQL_API_KEY");
        var tasks = SweBench.Tasks(args, option);
        int rounds = int.Parse(option(args, "--rounds") ?? "10", CultureInfo.InvariantCulture);
        var kinds = (option(args, "--improve") ?? "playbook").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .ToHashSet(StringComparer.Ordinal);
        foreach (string k in kinds.Where(k => k is not ("playbook" or "entail" or "lora")))
        {
            throw new CliException($"--improve takes playbook, entail and lora (not '{k}')");
        }
        bool external = option(args, "--improver-endpoint") is not null;
        string improverEndpoint = (option(args, "--improver-endpoint") ?? endpoint).TrimEnd('/');
        string improverModel = option(args, "--improver-model") ?? model;
        // An external improver takes its own key (an OpenAI-style one); the model under test's improves itself under its key.
        string? improverKey = option(args, "--improver-key")
            ?? (external ? Environment.GetEnvironmentVariable("AMQL_IMPROVER_KEY") ?? Environment.GetEnvironmentVariable("OPENAI_API_KEY") : key);
        int improverTokens = int.Parse(option(args, "--improver-max-tokens") ?? "8192", CultureInfo.InvariantCulture);
        // A teacher: another model that attempts what the model under test failed; what it resolves is LoRA training data.
        string? teacherEndpoint = option(args, "--teacher-endpoint")?.TrimEnd('/');
        string? teacherModel = option(args, "--teacher-model");
        string? teacherKey = option(args, "--teacher-key") ?? Environment.GetEnvironmentVariable("AMQL_TEACHER_KEY");
        if (teacherEndpoint is null != teacherModel is null)
        {
            throw new CliException("a teacher takes both --teacher-endpoint <url/v1> and --teacher-model <name>");
        }
        if (teacherEndpoint is not null && !kinds.Contains("lora"))
        {
            throw new CliException("a teacher's passed attempts train a LoRA: add lora to --improve");
        }
        var teacherSampling = teacherEndpoint is null ? null : SweBench.Sampling(
            [.. new[] { "--max-tokens", option(args, "--teacher-max-tokens") ?? "16384" },
             .. (option(args, "--teacher-effort") is { } te ? new[] { "--effort", te } : []),
             .. (option(args, "--teacher-request") is { } tr ? new[] { "--request", tr } : []), "--stream"], option, has);
        string playbook = option(args, "--playbook") is { } pb ? File.ReadAllText(pb) : "";
        bool failingOnly = has(args, "--failing-only");
        bool resume = has(args, "--continue");
        var attemptOptions = SweBench.Options(args, option, has);
        bool quiet = has(args, "--quiet");
        string outDir = option(args, "--out") ?? Path.Combine("runs", "swe-improve-" + DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture));
        Directory.CreateDirectory(outDir);
        var sampling = SweBench.Sampling(args, option, has);
        string? entailReference = null;
        if (kinds.Contains("entail"))
        {
            string? path = option(args, "--entail-reference") ?? FindUp(Path.Combine("docs", "entail-language.md"));
            entailReference = path is not null && File.Exists(path) ? File.ReadAllText(path)
                : throw new CliException("--improve entail gives the improver the Entail language reference: name it with --entail-reference <docs/entail-language.md>");
        }
        var loraArguments = (option(args, "--lora-arguments") ?? "--rank 8 --steps 40 --keep-best")
            .Split(' ', StringSplitOptions.RemoveEmptyEntries);

        using var subject = Client(key, TimeSpan.FromMinutes(20));
        using var improverHttp = Client(improverKey, TimeSpan.FromMinutes(30));
        using var teacherHttp = Client(teacherKey, TimeSpan.FromMinutes(30));
        var taught = new HashSet<string>(StringComparer.Ordinal);
        var server = kinds.Overlaps(["entail", "lora"]) ? new AdapterServer(subject, endpoint, model, Console.WriteLine) : null;
        string stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);

        Console.WriteLine($"swe-bench improve: {tasks.Count} tasks, up to {rounds} rounds, improving {string.Join(", ", kinds)}" +
                          $"{(attemptOptions.Staged ? ", staged attempts" : "")}{(resume ? ", each round going on from the last" : "")}; " +
                          $"improver {improverModel}{(external ? $" at {improverEndpoint}" : " (the model itself)")}");
        var report = new JsonArray();
        var passed = new Dictionary<string, SweBench.TaskResult>(StringComparer.Ordinal);
        var successes = new Dictionary<string, List<(JsonArray Messages, JsonArray Tools)>>(StringComparer.Ordinal);
        // --continue: what each unresolved task's last attempt left, for the next round to go on from.
        var workspaces = new Dictionary<string, (VirtualFileSystem Files, bool Built)>(StringComparer.Ordinal);
        var adapters = new List<(string Name, string Kind, int Round)>();
        var notes = new List<string>();
        (int Resolved, string Playbook, int Round) best = (-1, playbook, 0);
        bool done = false;
        for (int round = 1; round <= rounds; round++)
        {
            Console.WriteLine($"\n== round {round} ==");
            var toRun = failingOnly ? tasks.Where(t => !passed.ContainsKey(t.Id)).ToList() : tasks;
            var results = new List<SweBench.TaskResult>();
            var failed = new List<FailedAttempt>();
            string roundDir = Path.Combine(outDir, $"round-{round}");
            foreach (var task in toRun)
            {
                Console.WriteLine($"{task.Id}{(task.Difficulty is null ? "" : $" ({task.Difficulty})")}");
                var contexts = new List<(JsonArray Messages, JsonArray Tools)>();
                string? evidence = null;
                var r = SweBench.Attempt(subject, endpoint, model, task, sampling, roundDir, quiet ? _ => { } : Console.WriteLine, attemptOptions with
                {
                    Playbook = playbook,
                    Resume = resume && workspaces.TryGetValue(task.Id, out var left) ? left.Files : null,
                    Transcript = (m, t) => contexts.Add((m, t)),
                    Ended = (files, visible, text) =>
                    {
                        evidence = text;
                        // Work that no longer builds does not replace work that did.
                        if (resume && (visible.Built || !workspaces.TryGetValue(task.Id, out var old) || !old.Built))
                        {
                            workspaces[task.Id] = (files.Clone(), visible.Built);
                        }
                    },
                });
                results.Add(r);
                Console.WriteLine($"  {(r.Resolved ? "RESOLVED" : "unresolved")}  fail_to_pass {r.FailToPassPassed}/{r.FailToPass}, " +
                                  $"pass_to_pass {r.PassToPassPassed}/{r.PassToPass}, {r.Turns} turns{(r.Error is null ? "" : $"; {r.Error}")}");
                if (r.Resolved)
                {
                    passed[task.Id] = r;
                    if (contexts.Count > 0)
                    {
                        successes[task.Id] = contexts;
                    }
                }
                else
                {
                    if (!failingOnly)
                    {
                        passed.Remove(task.Id);
                    }
                    // A staged attempt is several conversations: the steps of each, the budget shared between them.
                    var summaries = contexts.Select(c => Summarise(c.Messages, Math.Max(8, 40 / Math.Max(1, contexts.Count)))).ToList();
                    failed.Add(new FailedAttempt(task.Id, task.Problem,
                        $"fail_to_pass {r.FailToPassPassed}/{r.FailToPass}, pass_to_pass {r.PassToPassPassed}/{r.PassToPass}",
                        r.Error, r.Completion, string.Join("\n- (a new conversation)\n", summaries.Select(s => s.Steps)),
                        summaries.LastOrDefault().LastReply ?? "", evidence));
                }
            }
            int resolved = failingOnly ? passed.Count : results.Count(r => r.Resolved);
            var entry = new JsonObject
            {
                ["round"] = round,
                ["resolved"] = resolved,
                ["total"] = tasks.Count,
                ["playbook"] = playbook,
                ["adapters"] = new JsonArray(adapters.Select(a => (JsonNode?)$"{a.Kind}:{a.Name}").ToArray()),
                ["results"] = JsonSerializer.SerializeToNode(results),
            };
            report.Add(entry);
            Console.WriteLine($"round {round}: {resolved}/{tasks.Count} resolved");
            if (resolved == tasks.Count)
            {
                done = true;
                best = (resolved, playbook, round);
                break;
            }
            notes.Clear();
            if (!failingOnly && resolved < best.Resolved)
            {
                // Worse than the best round: undo what came after it and say so.
                Console.WriteLine($"  worse than round {best.Round} ({best.Resolved}): undoing the changes since");
                playbook = best.Playbook;
                foreach (var a in adapters.Where(a => a.Round > best.Round).ToList())
                {
                    server!.Remove(a.Name, a.Kind);
                    adapters.Remove(a);
                }
                notes.Add($"The last revision lowered the score from {best.Resolved} to {resolved} and was undone: the playbook below is the best one so far. Try something different.");
                entry["undone"] = true;
            }
            else
            {
                best = (resolved, playbook, round);
            }
            if (round == rounds)
            {
                break;
            }

            // ── teach: the teacher attempts, once, each task the model has not resolved ──
            if (teacherEndpoint is not null)
            {
                foreach (var task in tasks.Where(t => !passed.ContainsKey(t.Id) && taught.Add(t.Id)))
                {
                    Console.WriteLine($"teacher {teacherModel}: {task.Id}");
                    var contexts = new List<(JsonArray Messages, JsonArray Tools)>();
                    var r = SweBench.Attempt(teacherHttp, teacherEndpoint, teacherModel!, task, teacherSampling!, Path.Combine(outDir, "teacher"),
                        quiet ? _ => { } : Console.WriteLine, attemptOptions with { Playbook = "", Transcript = (m, t) => contexts.Add((m, t)) });
                    Console.WriteLine($"  {(r.Resolved ? "RESOLVED" : "unresolved")}  fail_to_pass {r.FailToPassPassed}/{r.FailToPass}, " +
                                      $"pass_to_pass {r.PassToPassPassed}/{r.PassToPass}, {r.Turns} turns{(r.Error is null ? "" : $"; {r.Error}")}");
                    (entry["teacher"] as JsonArray ?? (JsonArray)(entry["teacher"] = new JsonArray())).Add(JsonSerializer.SerializeToNode(r));
                    if (r.Resolved && contexts.Count > 0)
                    {
                        successes[task.Id] = contexts;
                    }
                }
            }

            // ── improve ──
            if (server?.LastEntailError is { } compileError)
            {
                notes.Add($"The Entail program you wrote last round was not loaded. The server said:\n{compileError}");
                server.LastEntailError = null;
            }
            string user = ImproverPrompt(playbook, round, resolved, tasks.Count, failed, notes);
            string system = ImproverSystem + (entailReference is null ? "" : ImproverEntail + "\n\n# Entail language reference\n\n" + entailReference);
            Improvement improvement;
            try
            {
                var reply = SweBench.Complete(improverHttp, improverEndpoint, new JsonObject
                {
                    ["model"] = improverModel,
                    ["messages"] = new JsonArray(new JsonObject { ["role"] = "system", ["content"] = system },
                        new JsonObject { ["role"] = "user", ["content"] = user }),
                    ["max_tokens"] = improverTokens,
                    ["temperature"] = 0.3,
                }, out _, out _);
                improvement = Parse((string?)reply["content"] ?? "");
            }
            catch (Exception e) when (e is HttpRequestException or TaskCanceledException or JsonException)
            {
                improvement = new Improvement(null, null, null, $"the improver did not answer: {e.Message}");
            }
            entry["improvement"] = new JsonObject
            {
                ["analysis"] = improvement.Analysis,
                ["playbook"] = improvement.Playbook,
                ["entail"] = improvement.EntailProgram,
                ["error"] = improvement.Error,
            };
            if (improvement.Error is { } why)
            {
                Console.WriteLine($"  improver: {why}; the next round runs as this one did");
            }
            else
            {
                Console.WriteLine($"  improver: {SweBench.Clip((improvement.Analysis ?? "").Replace('\n', ' '), 300)}");
                playbook = kinds.Contains("playbook") ? improvement.Playbook ?? playbook : playbook;
                File.WriteAllText(Path.Combine(outDir, $"playbook-r{round + 1}.md"), playbook);
            }
            if (server is not null && kinds.Contains("entail") && improvement.EntailProgram is { } program)
            {
                string name = $"swe-improve-{stamp}-r{round}-entail";
                if (server.Entail(name, program))
                {
                    adapters.Add((name, "entail", round));
                }
            }
            if (server is not null && kinds.Contains("lora") && successes.Count > 0)
            {
                var lines = successes.SelectMany(s => s.Value.SelectMany((c, i) => TrainingLines($"{s.Key}-{i}", c.Messages, c.Tools))).ToList();
                string name = $"swe-improve-{stamp}-r{round}-lora";
                if (server.Lora(name, lines, loraArguments))
                {
                    // One LoRA at a time: the newest, trained on every passed task so far, replaces the last.
                    foreach (var old in adapters.Where(a => a.Kind == "lora").ToList())
                    {
                        server.Remove(old.Name, old.Kind);
                        adapters.Remove(old);
                    }
                    adapters.Add((name, "lora", round));
                }
            }
            Write(outDir, report, done, best);
        }
        Write(outDir, report, done, best);
        Console.WriteLine(done
            ? $"\nevery task resolved after {report.Count} round(s); report in {outDir}"
            : $"\nnot every task resolved; best round {best.Round} with {best.Resolved}/{tasks.Count}; report in {outDir}");
        if (adapters.Count > 0)
        {
            Console.WriteLine($"adapters left loaded on {model}: {string.Join(", ", adapters.Select(a => $"{a.Name} ({a.Kind})"))}");
        }
        CliProgress.Result(new { command = "swe-bench improve", done, rounds = report.Count, resolved = best.Resolved, total = tasks.Count });
        return done ? 0 : 1;
    }

    private static void Write(string outDir, JsonArray report, bool done, (int Resolved, string Playbook, int Round) best)
    {
        File.WriteAllText(Path.Combine(outDir, "improve.json"), new JsonObject
        {
            ["done"] = done,
            ["best_round"] = best.Round,
            ["best_resolved"] = best.Resolved,
            ["rounds"] = report.DeepClone(),
        }.ToJsonString(new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
        File.WriteAllText(Path.Combine(outDir, "playbook-best.md"), best.Playbook);
    }

    private static HttpClient Client(string? key, TimeSpan timeout)
    {
        var http = new HttpClient { Timeout = timeout };
        if (key is { Length: > 0 })
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
        }
        return http;
    }

    private static string? FindUp(string relative)
    {
        foreach (string start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            for (var dir = new DirectoryInfo(start); dir is not null; dir = dir.Parent)
            {
                string candidate = Path.Combine(dir.FullName, relative);
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }
        }
        return null;
    }

    /// <summary>
    /// The model's server for adapter improvements: an adapter run (<c>/amql/adapter-runs</c>) builds the adapter over the
    /// model as it serves now, and <c>PUT /v1/models/{id}/adapters/{name}</c> loads the result beside or into it.
    /// </summary>
    private sealed class AdapterServer(HttpClient http, string endpoint, string model, Action<string> log)
    {
        private readonly string _root = endpoint.EndsWith("/v1", StringComparison.Ordinal) ? endpoint[..^3] : endpoint;

        /// <summary>Why the last Entail program was not loaded (a compile error, or the run refused), for the improver.</summary>
        public string? LastEntailError { get; set; }

        public bool Entail(string name, string program)
        {
            log($"  entail: compiling {name}");
            var run = Build(name, "entail", new() { ["program.entail.txt"] = program },
                new JsonObject { ["kind"] = "entail", ["over"] = model, ["program"] = "program.entail.txt" });
            if (run.Error is { } error)
            {
                LastEntailError = error;
                log($"  entail: not loaded: {SweBench.Clip(error, 300)}");
                return false;
            }
            return Load(name, "entail", run.Zip!);
        }

        public bool Lora(string name, List<JsonObject> lines, string[] arguments)
        {
            if (lines.Count == 0)
            {
                return false;
            }
            log($"  lora: training {name} on {lines.Count} replies from passed attempts");
            var run = Build(name, "lora", new() { ["data.jsonl"] = string.Join('\n', lines.Select(l => l.ToJsonString())) + "\n" },
                new JsonObject
                {
                    ["kind"] = "lora", ["over"] = model, ["data"] = "data.jsonl",
                    ["arguments"] = new JsonArray(arguments.Select(a => (JsonNode?)a).ToArray()),
                });
            if (run.Error is { } error)
            {
                log($"  lora: not loaded: {SweBench.Clip(error, 300)}");
                return false;
            }
            return Load(name, "lora", run.Zip!);
        }

        public void Remove(string name, string kind)
        {
            using var r = Send(HttpMethod.Delete, $"/v1/models/{Uri.EscapeDataString(model)}/adapters/{Uri.EscapeDataString(name)}?kind={kind}", null);
            log($"  removed {kind} adapter {name}: {(int)r.StatusCode}");
        }

        private (byte[]? Zip, string? Error) Build(string name, string kind, Dictionary<string, string> inputs, JsonObject body)
        {
            string run = "/amql/adapter-runs/" + Uri.EscapeDataString(name);
            foreach (var (file, text) in inputs)
            {
                using var put = Send(HttpMethod.Put, $"{run}/input/{Uri.EscapeDataString(file)}", new ByteArrayContent(Encoding.UTF8.GetBytes(text)));
                if (!put.IsSuccessStatusCode)
                {
                    return (null, $"uploading {file}: {Text(put)}");
                }
            }
            using (var start = Send(HttpMethod.Post, run, new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json")))
            {
                if (!start.IsSuccessStatusCode)
                {
                    return (null, $"starting the {kind} run: {Text(start)}");
                }
            }
            JsonNode? state = null;
            for (var deadline = DateTime.UtcNow.AddHours(6); DateTime.UtcNow < deadline;)
            {
                Thread.Sleep(TimeSpan.FromSeconds(5));
                using var poll = Send(HttpMethod.Get, run, null);
                if (!poll.IsSuccessStatusCode)
                {
                    return (null, $"following the {kind} run: {Text(poll)}");
                }
                state = JsonNode.Parse(poll.Content.ReadAsStringAsync().GetAwaiter().GetResult());
                if ((string?)state?["state"] is not ("running" or "new"))
                {
                    break;
                }
            }
            if ((string?)state?["state"] != "finished")
            {
                return (null, $"the {kind} run {(string?)state?["state"] ?? "did not end"}: {(string?)state?["message"]}");
            }
            using var zip = Send(HttpMethod.Get, $"{run}/files/adapter.zip", null);
            return zip.IsSuccessStatusCode ? (zip.Content.ReadAsByteArrayAsync().GetAwaiter().GetResult(), null) : (null, $"adapter.zip: {Text(zip)}");
        }

        private bool Load(string name, string kind, byte[] zip)
        {
            var content = new ByteArrayContent(zip);
            content.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
            using var r = Send(HttpMethod.Put, $"/v1/models/{Uri.EscapeDataString(model)}/adapters/{Uri.EscapeDataString(name)}?kind={kind}&when=idle", content);
            log($"  {kind}: {(r.IsSuccessStatusCode ? "loaded" : "not loaded")} {name}{(r.IsSuccessStatusCode ? "" : ": " + Text(r))}");
            return r.IsSuccessStatusCode;
        }

        private HttpResponseMessage Send(HttpMethod method, string path, HttpContent? content)
        {
            var request = new HttpRequestMessage(method, _root + path) { Content = content };
            return http.SendAsync(request).GetAwaiter().GetResult();
        }

        private static string Text(HttpResponseMessage r)
        {
            string text = r.Content.ReadAsStringAsync().GetAwaiter().GetResult();
            try
            {
                return JsonNode.Parse(text) is JsonObject o && o["error"] is JsonObject error ? (string?)error["message"] ?? text : text;
            }
            catch (JsonException)
            {
                return $"HTTP {(int)r.StatusCode}: {SweBench.Clip(text, 300)}";
            }
        }
    }
}
