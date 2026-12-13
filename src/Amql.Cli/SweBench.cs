using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Amql.Bench;
using Amql.Bench.Tools;

namespace Amql.Cli;

/// <summary>
/// <c>amql-cli swe-bench</c>: an agentic software-engineering benchmark in the
/// style of DeepSWE / SWE-bench. Each task is a small C# repository with an
/// issue; the model works on an in-memory copy of it through a coding toolset
/// modelled on Ariadne's (anchored read/edit, create, list, glob, search,
/// build, test suites, a terminal, a task list, report_completion) over an
/// OpenAI-compatible <c>/v1/chat/completions</c> endpoint, and is graded by
/// tests it never saw: resolved when every FAIL_TO_PASS test passes and every
/// PASS_TO_PASS test still does.
/// <para>
/// Nothing the model does reaches the machine. Files live in a
/// <see cref="VirtualFileSystem"/>; builds and tests compile and run in memory
/// under an API allow-list and a step budget; the terminal is a small virtual
/// shell. See <see cref="Amql.Bench.Sandbox.CSharpSandbox"/>.
/// </para>
/// </summary>
internal static class SweBench
{
    public sealed record TaskResult(string Id, bool Resolved, int FailToPassPassed, int FailToPass, int PassToPassPassed, int PassToPass,
        int Turns, int ToolCalls, int FailedCalls, string? Completion, string[] ChangedFiles, string[] DeletedFiles, Dictionary<string, int> Tools,
        long PromptTokens, long CompletionTokens, double Seconds, string? Error);

    public static int Run(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        string mode = args.Length > 0 ? args[0] : "";
        var rest = args.Skip(1).ToArray();
        return mode switch
        {
            "run" => RunTasks(rest, option, has),
            "check" => Check(rest, option),
            "tools" => PrintTools(),
            "improve" => SweImprove.Run(rest, option, has),
            _ => throw new CliException("swe-bench takes 'run', 'improve', 'check' or 'tools' (see --help)"),
        };
    }

    internal static List<SweTask> Tasks(string[] args, Func<string[], string, string?> option)
    {
        try
        {
            return SweTask.LoadAll(option(args, "--tasks") ?? "benchmarks/swe", option(args, "--task"));
        }
        catch (Exception e) when (e is DirectoryNotFoundException or ArgumentException)
        {
            throw new CliException(e.Message);
        }
    }

    // swe-bench check [--tasks dir] [--task a,b]
    private static int Check(string[] args, Func<string[], string, string?> option)
    {
        var tasks = Tasks(args, option);
        int sound = 0;
        foreach (var task in tasks)
        {
            var clock = Stopwatch.StartNew();
            var problems = task.Check();
            if (problems.Count == 0)
            {
                sound++;
                Console.WriteLine($"{task.Id,-28} ok ({task.FailToPass.Length} fail_to_pass, {task.PassToPass.Length} pass_to_pass, {clock.Elapsed.TotalSeconds:F1}s)");
            }
            else
            {
                Console.WriteLine($"{task.Id,-28} BROKEN");
                foreach (string p in problems)
                {
                    Console.WriteLine($"  -- {p}");
                }
            }
        }
        Console.WriteLine($"\n{sound}/{tasks.Count} tasks sound");
        return sound == tasks.Count ? 0 : 1;
    }

    private static int PrintTools()
    {
        var toolset = new CodingToolset(new VirtualFileSystem(), "Workspace");
        Console.WriteLine(toolset.Definitions().ToJsonString(new JsonSerializerOptions
        {
            WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        }));
        return 0;
    }

    internal const string SystemPrompt = """
        You are a software engineer working in a C# repository at /repo, the working directory. Fix the issue the user describes.

        The repository is one .NET project: every .cs file in it is compiled together, with xUnit-style tests ([Fact], [Theory] with
        [InlineData], Assert). Use the tools to explore the code, make the change, and verify it: read files with read_file and edit
        them with edit_file using the line anchors read_file returns; build with run_build; find the test suite with list_test_suites
        and run it with run_tests (details of failures come from get_test_results). Add or update tests for the behaviour you fix.
        Code here may use only the core library: System, collections, LINQ, text, regular expressions, globalisation and numerics.

        Keep a task list with update_task_list for multi-step work. When the fix is complete and verified, call report_completion,
        citing as evidence the correlation_id of the passing test run.
        """;

    internal static JsonObject Complete(HttpClient http, string endpoint, JsonObject body, out long promptTokens, out long completionTokens)
    {
        using var response = http.PostAsync($"{endpoint}/chat/completions",
            new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json")).GetAwaiter().GetResult();
        string text = response.Content.ReadAsStringAsync().GetAwaiter().GetResult();
        if (!response.IsSuccessStatusCode)
        {
            throw new HttpRequestException($"{(int)response.StatusCode}: {(text.Length > 300 ? text[..300] : text)}");
        }
        var root = JsonNode.Parse(text)!;
        promptTokens = root["usage"]?["prompt_tokens"]?.GetValue<long>() ?? 0;
        completionTokens = root["usage"]?["completion_tokens"]?.GetValue<long>() ?? 0;
        return root["choices"]![0]!["message"]!.AsObject();
    }

    internal static string Clip(string text, int max) => text.Length <= max ? text : text[..max] + "…";

    /// <summary>The model's arguments as JSON again (arrays and objects arrive as JSON text).</summary>
    private static string ArgumentsJson(Dictionary<string, string> args)
    {
        var o = new JsonObject();
        foreach (var (k, v) in args)
        {
            JsonNode? node = JsonValue.Create(v);
            if (v.TrimStart() is ['[' or '{', ..] || v is "true" or "false")
            {
                try { node = JsonNode.Parse(v); } catch (JsonException) { }
            }
            o[k] = node;
        }
        return o.ToJsonString();
    }

    /// <param name="playbook">Guidance added to the system prompt (swe-bench improve); null for none.</param>
    /// <param name="transcript">Gets the conversation as it ended and the tools it was offered.</param>
    internal static TaskResult Attempt(HttpClient http, string endpoint, string model, SweTask task, JsonObject sampling, string? keepDir,
        Action<string> log, string? playbook = null, Action<JsonArray, JsonArray>? transcript = null)
    {
        string basePrompt = playbook is { Length: > 0 } ? SystemPrompt + "\n\n" + PlaybookHeading + "\n" + playbook.Trim() : SystemPrompt;
        var clock = Stopwatch.StartNew();
        var start = task.Repo();
        var toolset = new CodingToolset(start.Clone(), task.Id);
        var system = new JsonObject { ["role"] = "system", ["content"] = basePrompt };
        var messages = new JsonArray { system, new JsonObject { ["role"] = "user", ["content"] = task.Problem } };
        var tools = toolset.Definitions();
        var usage = new Dictionary<string, int>(StringComparer.Ordinal);
        int turns = 0, calls = 0, failed = 0, idle = 0;
        long prompt = 0, completion = 0;
        string? error = null;
        try
        {
            while (turns < task.MaxTurns && !toolset.Finished && idle < 3)
            {
                turns++;
                system["content"] = toolset.TaskListReminder() is { } tasks ? basePrompt + "\n" + tasks : basePrompt;
                var body = sampling.DeepClone().AsObject();
                body["model"] = model;
                body["messages"] = messages.DeepClone();
                body["tools"] = tools.DeepClone();
                var reply = Complete(http, endpoint, body, out long p, out long c);
                prompt += p;
                completion += c;
                var (found, _) = ToolEval.ExtractCalls(reply);
                string content = reply["content"]?.GetValue<string>() ?? "";
                var assistant = new JsonObject { ["role"] = "assistant", ["content"] = content };
                if (found.Count == 0)
                {
                    idle++;
                    messages.Add(assistant);
                    log($"    turn {turns}: no tool call: {Clip(content.Replace('\n', ' '), 160)}");
                    messages.Add(new JsonObject
                    {
                        ["role"] = "user",
                        ["content"] = "Continue with the tools. When the fix is done and verified, call report_completion.",
                    });
                    continue;
                }
                idle = 0;
                var ids = found.Select((f, i) => f.Id ?? $"call_{turns}_{i}").ToList();
                assistant["tool_calls"] = new JsonArray(found.Select((f, i) => (JsonNode)new JsonObject
                {
                    ["id"] = ids[i],
                    ["type"] = "function",
                    ["function"] = new JsonObject { ["name"] = f.Name, ["arguments"] = ArgumentsJson(f.Args) },
                }).ToArray());
                messages.Add(assistant);
                for (int i = 0; i < found.Count; i++)
                {
                    var call = found[i];
                    calls++;
                    usage[call.Name] = usage.GetValueOrDefault(call.Name) + 1;
                    var result = toolset.Invoke(call.Name, call.Args, ids[i]);
                    if (!result.Ok) failed++;
                    log($"    turn {turns}: {call.Name}({Clip(string.Join(", ", call.Args.Select(a => $"{a.Key}={a.Value.Replace('\n', ' ')}")), 140)})" +
                        $" -> {(result.Ok ? "" : "FAILED ")}{Clip(result.Content.Replace('\n', ' '), 110)}");
                    messages.Add(new JsonObject { ["role"] = "tool", ["tool_call_id"] = ids[i], ["content"] = result.Content });
                }
            }
        }
        catch (Exception e) when (e is HttpRequestException or TaskCanceledException or JsonException or InvalidOperationException)
        {
            error = e.Message;
            log($"    request failed: {e.Message}");
        }

        transcript?.Invoke(messages, tools);
        var (changed, deleted) = toolset.Files.Diff(start);
        if (keepDir is not null)
        {
            string trajectory = Path.Combine(keepDir, task.Id);
            Directory.CreateDirectory(trajectory);
            File.WriteAllText(Path.Combine(trajectory, "messages.json"), messages.ToJsonString(new JsonSerializerOptions
            {
                WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
            }));
            string root = Path.GetFullPath(Path.Combine(trajectory, "changed"));
            foreach (string r in changed)
            {
                // Virtual paths never leave their root, but check before writing a real file from one.
                string target = Path.GetFullPath(Path.Combine(root, r));
                if (!target.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) continue;
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                File.WriteAllText(target, toolset.Files.Read(r));
            }
        }
        var grade = task.Score(toolset.Files);
        return new TaskResult(task.Id, grade.Resolved(task), grade.FailToPassPassed, task.FailToPass.Length, grade.PassToPassPassed,
            task.PassToPass.Length, turns, calls, failed, toolset.Completion?["status"]?.ToString(), [.. changed], [.. deleted], usage,
            prompt, completion, clock.Elapsed.TotalSeconds, error ?? (grade.Built ? null : $"does not build: {grade.BuildError}"));
    }

    /// <summary>The heading the playbook goes under in the system prompt.</summary>
    internal const string PlaybookHeading = "Lessons from earlier attempts at tasks like this one (follow them):";

    /// <summary>The relation <c>--check-before-finish</c> sends (amql-server's <c>check_before_finish</c>):
    /// after an edit, a build or a test run before the turn ends or reports completion.</summary>
    private const string CheckBeforeFinish = "edit_file|create_file:run_build|run_tests:report_completion";

    // swe-bench run --endpoint <url> [--model m] [--tasks dir] [--task a,b] [--attempts 1] [--max-tokens 4096]
    //   [--no-think | --effort e] [--temperature 0] [--out <dir>] [--quiet] [--check-before-finish] [--seen-values]
    private static int RunTasks(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        string endpoint = (option(args, "--endpoint") ?? "http://127.0.0.1:8080/v1").TrimEnd('/');
        string model = option(args, "--model") ?? "default";
        var tasks = Tasks(args, option);
        int attempts = int.Parse(option(args, "--attempts") ?? "1");
        string? outDir = option(args, "--out");
        bool quiet = has(args, "--quiet");
        var sampling = Sampling(args, option, has);
        if (outDir is not null)
        {
            Directory.CreateDirectory(outDir);
        }
        string? playbook = option(args, "--playbook") is { } pb ? File.ReadAllText(pb) : null;
        return RunWith(endpoint, model, tasks, attempts, outDir, quiet, sampling, playbook);
    }

    /// <summary>The request fields the run options set (sampling, thinking, the server's call rules).</summary>
    internal static JsonObject Sampling(string[] args, Func<string[], string, string?> option, Func<string[], string, bool> has)
    {
        var sampling = new JsonObject
        {
            ["temperature"] = double.Parse(option(args, "--temperature") ?? "0", System.Globalization.CultureInfo.InvariantCulture),
            ["max_tokens"] = int.Parse(option(args, "--max-tokens") ?? "4096"),
        };
        if (has(args, "--no-think"))
        {
            sampling["chat_template_kwargs"] = new JsonObject { ["enable_thinking"] = false };
        }
        if (option(args, "--effort") is { } effort)
        {
            sampling["reasoning_effort"] = effort;
        }
        // amql-server's check-before-finish rule, for this toolset: after an edit, the turn may not end
        // (no call, or report_completion) before a build or a test run. Other servers ignore the field.
        if (has(args, "--check-before-finish"))
        {
            sampling["check_before_finish"] = CheckBeforeFinish;
        }
        if (has(args, "--seen-values"))
        {
            // The server's seen-value rule for this toolset's own tools: a file read or edited is one in view,
            // a path made of names the conversation has shown. create_file and the rest stay free.
            sampling["seen_values"] = new JsonObject { ["read_file"] = new JsonArray("path"), ["edit_file"] = new JsonArray("path") };
        }
        return sampling;
    }

    private static int RunWith(string endpoint, string model, List<SweTask> tasks, int attempts, string? outDir, bool quiet, JsonObject sampling,
        string? playbook)
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(20) };
        var results = new List<TaskResult>();
        var clock = Stopwatch.StartNew();
        foreach (var task in tasks)
        {
            for (int a = 0; a < attempts; a++)
            {
                Console.WriteLine($"{task.Id}{(task.Difficulty is null ? "" : $" ({task.Difficulty})")}{(attempts > 1 ? $" attempt {a + 1}" : "")}");
                var r = Attempt(http, endpoint, model, task, sampling,
                    outDir is null ? null : attempts > 1 ? Path.Combine(outDir, $"attempt{a + 1}") : outDir,
                    quiet ? _ => { } : Console.WriteLine, playbook);
                results.Add(r);
                Console.WriteLine($"  {(r.Resolved ? "RESOLVED" : "unresolved")}  fail_to_pass {r.FailToPassPassed}/{r.FailToPass}, " +
                                  $"pass_to_pass {r.PassToPassPassed}/{r.PassToPass}, {r.Turns} turns, {r.ToolCalls} calls ({r.FailedCalls} failed), " +
                                  $"completion {r.Completion ?? "not reported"}, changed [{string.Join(", ", r.ChangedFiles)}], " +
                                  $"{r.CompletionTokens:N0} tokens out, {r.Seconds:F0}s{(r.Error is null ? "" : $"; {r.Error}")}");
            }
        }

        int resolved = results.Count(r => r.Resolved);
        var byTask = results.GroupBy(r => r.Id).ToList();
        int anyResolved = byTask.Count(g => g.Any(r => r.Resolved));
        Console.WriteLine();
        Console.WriteLine($"swe-bench: {resolved}/{results.Count} attempts resolved ({100.0 * resolved / Math.Max(1, results.Count):F1}%)" +
                          (attempts > 1 ? $"; pass@{attempts} {anyResolved}/{byTask.Count}" : "") +
                          $"; {results.Sum(r => r.CompletionTokens):N0} tokens out, {clock.Elapsed.TotalMinutes:F1} min");
        if (outDir is not null)
        {
            File.WriteAllText(Path.Combine(outDir, "report.json"), JsonSerializer.Serialize(new
            {
                endpoint, model, attempts, resolved, total = results.Count, passAtK = anyResolved, tasks = byTask.Count,
                sampling = JsonNode.Parse(sampling.ToJsonString()), results,
            }, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"report and trajectories in {outDir}");
        }
        CliProgress.Result(new { command = "swe-bench", resolved, total = results.Count });
        return resolved == results.Count ? 0 : 1;
    }
}
